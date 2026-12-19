"""Encode raw UAV images and satellite crops once with one shared backbone."""
from pathlib import Path
import argparse
import torch
from torch.utils.data import DataLoader
from data import load_manifest, audit_splits, GalleryImages, QueryImages
from model import FrozenBackbone
from runtime import save_json, state_dict, state_hash


def encode(network, dataset, device, batch_size, workers):
    result = []
    for images in DataLoader(dataset, batch_size=batch_size, num_workers=workers):
        result.append(network(images.to(device)).cpu().half())
    return torch.cat(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True, help='共享 backbone 微調後的完整 checkpoint')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = load_manifest(args.manifest)
    audit = audit_splits(manifest)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    network = FrozenBackbone(args.checkpoint).to(args.device)
    for city, spec in manifest['maps'].items():
        crops = GalleryImages(spec)
        features = encode(network, crops, args.device, args.batch_size, args.workers)
        torch.save(dict(features=features, xy=crops.xy,
                        stride_m=float(spec.get('stride_px', 18)) * float(spec['mpp'])),
                   destination / (city + '_gallery.pt'))
    paths = list(dict.fromkeys(x['image'] for r in manifest['routes'] for x in r['observations']))
    features = encode(network, QueryImages(paths), args.device, args.batch_size, args.workers)
    lookup = {p: index for index, p in enumerate(paths)}
    splits = {k: [] for k in ['train', 'val', 'test']}
    for route in manifest['routes']:
        observations = route['observations']
        record = dict(name=route['name'], known_start=torch.tensor(route['known_start']).float(),
                      waypoints=torch.tensor(route['waypoints']).float(),
                      gt_xy=torch.tensor([x['xy'] for x in observations]).float(),
                      frame_ids=torch.tensor([x.get('frame_id', i) for i, x in enumerate(observations)]),
                      image_paths=[x['image'] for x in observations],
                      features=torch.stack([features[lookup[x['image']]] for x in observations]))
        if 'train_waypoint_frame_indices' in route:
            record['train_waypoint_frame_indices'] = torch.tensor(route['train_waypoint_frame_indices'], dtype=torch.long)
        if 'path_reference_points' in route:
            record['path_reference_points'] = torch.tensor(route['path_reference_points']).float()
        if 'geometry_key' in route:
            record['geometry_key'] = route['geometry_key']
        if 'score_mask' in route:
            record['score_mask'] = torch.tensor(route['score_mask'], dtype=torch.bool)
        splits[route['split']].append(record)
    for split, routes in splits.items():
        torch.save(routes, destination / (split + '.pt'))
    weights = state_dict(network.network)
    torch.save(weights, destination / 'backbone.pt')
    save_json(destination / 'feature_contract.json',
              dict(backbone_SHA256=state_hash(weights), shared_backbone=True,
                   backbone_resize=[224, 224], units='meters, East/North'))
    save_json(destination / 'split_audit.json', audit)


if __name__ == '__main__':
    main()
