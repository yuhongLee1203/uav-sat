"""匯出目前固定資料切分、候選中心及視覺訓練影像清單。"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from runtime import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--maps', required=True)
    parser.add_argument('--visual-pool-dir', required=True, help='Contains one city.pt file with image_paths and gt_xy per city')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.data_dir)
    maps = json.loads(Path(args.maps).read_text())
    for city, spec in maps.items():
        image = Path(spec['image'])
        spec['image'] = str((Path(args.maps).resolve().parent / image).resolve())
        gallery = torch.load(root / (city + '_gallery.pt'), map_location='cpu')
        xy = gallery['xy'].numpy()
        origin, mpp = spec['pixel_origin_xy'], float(spec['mpp'])
        spec['centers_pixels'] = np.column_stack([(xy[:, 0] - origin[0]) / mpp,
                                                 (origin[1] - xy[:, 1]) / mpp]).tolist()
        spec['centers_xy'] = xy.tolist()
        spec['crop_px'] = 256
        spec['stride_px'] = 18
    routes = []
    for split in ['train', 'val', 'test']:
        for row in torch.load(root / (split + '.pt'), map_location='cpu'):
            observations = [dict(image=str(Path(path).resolve()), xy=xy.tolist(), frame_id=int(frame))
                            for path, xy, frame in zip(row['image_paths'], row['gt_xy'], row['frame_ids'])]
            route = dict(name=row['name'], split=split, known_start=row['known_start'].tolist(),
                         waypoints=row['waypoints'].tolist(), observations=observations,
                         reference_provenance='Supplied static route reference; GT only for labels/scoring')
            if 'path_reference_points' in row:
                route['path_reference_points'] = row['path_reference_points'].tolist()
            if 'geometry_key' in row:
                route['geometry_key'] = row['geometry_key']
            if 'score_mask' in row:
                route['score_mask'] = row['score_mask'].tolist()
            routes.append(route)
    visual_train = []
    for city in maps:
        pool = torch.load(Path(args.visual_pool_dir) / (city + '.pt'), map_location='cpu')
        for image, xy in zip(pool['image_paths'], pool['gt_xy']):
            visual_train.append(dict(city=city, image=str(Path(image).resolve()), xy=xy.tolist()))
    manifest = dict(maps=maps, routes=routes, visual_train=visual_train)
    from data import audit_splits
    audit_splits(manifest)
    save_json(args.output, manifest)


if __name__ == '__main__':
    main()
