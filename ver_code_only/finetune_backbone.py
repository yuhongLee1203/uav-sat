"""Optional shared-backbone adaptation used by the 6.33m numerical profile.

Train pairs only; existing MobileNet blocks are unfrozen without changing the
network structure. Re-run prepare.py with the output checkpoint afterwards.
"""
from pathlib import Path
import argparse
import copy
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from data import load_manifest, audit_splits, GalleryImages, image_tensor
from model import FrozenBackbone, VisualHeads
from runtime import state_dict, state_hash, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--first-trainable-block', type=int, default=9)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    manifest = load_manifest(args.manifest)
    audit_splits(manifest)
    source = torch.load(args.checkpoint, map_location='cpu')
    net = FrozenBackbone(args.checkpoint).to(args.device)
    teacher_net = copy.deepcopy(net).requires_grad_(False)
    for block in list(net.network.features)[args.first_trainable_block:]:
        block.requires_grad_(True)
    net.eval()  # Preserve all BN running statistics.
    original = state_dict(net.network)
    visuals, teachers, galleries, entries = {}, {}, {}, {}
    for city in source['visual']:
        visual = VisualHeads().to(args.device)
        visual.load_state_dict(source['visual'][city])
        visuals[city] = visual
        teachers[city] = copy.deepcopy(visual).eval().requires_grad_(False)
        galleries[city] = GalleryImages(manifest['maps'][city])
        entries[city] = {}
    for route in manifest['routes']:
        if route['split'] == 'train':
            city = route['name'].split('/')[0]
            for row in route['observations']:
                entries[city][row['image']] = row
    groups = [dict(params=[p for p in net.parameters() if p.requires_grad], lr=args.learning_rate),
              dict(params=[p for v in visuals.values() for p in v.parameters()], lr=args.learning_rate)]
    optimizer = torch.optim.AdamW(groups, weight_decay=.001)
    history = []
    for epoch in range(args.epochs):
        losses = []
        for city, records in entries.items():
            records = list(records.values())
            crops = galleries[city]
            nearest = cKDTree(crops.xy.numpy()).query(np.asarray([r['xy'] for r in records]))[1]

            class Pairs(Dataset):
                def __len__(self):
                    return len(records)

                def __getitem__(self, index):
                    rotation = int(np.random.RandomState(2701 + epoch * 100000 + index).randint(4))
                    with Image.open(records[index]['image']) as image:
                        query = image_tensor(image.rotate(90 * rotation))
                    return query, crops[int(nearest[index])], torch.tensor(records[index]['xy']).float()

            visuals[city].train()
            for query, sat, xy in DataLoader(Pairs(), batch_size=args.batch_size, shuffle=True):
                query, sat, xy = query.to(args.device), sat.to(args.device), xy.to(args.device)
                images = F.interpolate(torch.cat([query, sat]), size=(224, 224), mode='bilinear',
                                       align_corners=False)
                qf, sf = net.network((images - net.mean) / net.std).chunk(2)
                q, s = visuals[city].encode_uav(qf), visuals[city].encode_sat(sf)
                scores = q @ s.T / .07
                close = torch.cdist(xy, xy) < 9.
                close.fill_diagonal_(False)
                scores = scores.masked_fill(close, -1e4)
                labels = torch.arange(len(query), device=args.device)
                contrastive = .5 * (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels))
                with torch.no_grad():
                    tqf, tsf = teacher_net(torch.cat([query, sat])).chunk(2)
                    tq, ts = teachers[city].encode_uav(tqf), teachers[city].encode_sat(tsf)
                retention = (q - tq).square().sum(-1).mean() + (s - ts).square().sum(-1).mean()
                loss = contrastive + .5 * retention
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 5.)
                optimizer.step()
                losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses))))
        print(history[-1], flush=True)
    backbone = state_dict(net.network)
    for key in original:
        if 'running_' in key or 'num_batches_tracked' in key:
            assert torch.equal(original[key], backbone[key]), key
    payload = dict(source, backbone=backbone, visual={c: state_dict(v) for c, v in visuals.items()},
                   backbone_feature_contract=dict(backbone_SHA256=state_hash(backbone), shared_backbone=True),
                   backbone_adaptation_history=history)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    save_json(str(args.output) + '.json', dict(history=history, BN_statistics_unchanged=True,
                                             Test_used_for_training=False,
                                             first_trainable_block=args.first_trainable_block))


if __name__ == '__main__':
    main()
