"""Export existing feature-cache route metadata, without exporting any features/weights.

--maps is a JSON dictionary of city -> image,mpp,pixel_origin_xy.
Pass --legacy-gallery CITY=PATH for original cache dictionaries containing
gallery.pixel and gallery.xy. The adapter infers the affine pixel origin and
preserves the original irregular edge-center grid exactly.
"""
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
    parser.add_argument('--legacy-gallery', action='append', default=[], metavar='CITY=FILE')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.data_dir)
    maps = json.loads(Path(args.maps).read_text())
    for city, spec in maps.items():
        image = Path(spec['image'])
        spec['image'] = str((Path(args.maps).resolve().parent / image).resolve())
        if 'pixel_origin_xy' in spec:
            gallery = torch.load(root / (city + '_gallery.pt'), map_location='cpu')
            xy = gallery['xy'].numpy()
            origin, mpp = spec['pixel_origin_xy'], float(spec['mpp'])
            spec['centers_pixels'] = np.column_stack([(xy[:, 0] - origin[0]) / mpp,
                                                     (origin[1] - xy[:, 1]) / mpp]).tolist()
            spec['centers_xy'] = xy.tolist()
    for item in args.legacy_gallery:
        city, filename = item.split('=', 1)
        raw = torch.load(filename, map_location='cpu')['gallery']
        xy = raw['xy'].clone()
        xy[:, 1] *= -1
        order = torch.argsort(xy[:, 1] * 10000 + xy[:, 0])
        current = torch.load(root / (city + '_gallery.pt'), map_location='cpu')
        assert torch.equal(xy[order], current['xy'])
        px = np.asarray(raw['pixel'][order], dtype=float)
        positions = xy[order].numpy()
        mpp = float(maps[city]['mpp'])
        origin = np.column_stack([positions[:, 0] - px[:, 0] * mpp,
                                  positions[:, 1] + px[:, 1] * mpp])
        assert float(np.max(np.ptp(origin, axis=0))) < .001
        maps[city].update(pixel_origin_xy=origin.mean(0).tolist(), centers_pixels=px.tolist(),
                          centers_xy=positions.tolist(), crop_px=256)
    routes = []
    for split in ['train', 'val', 'test']:
        for row in torch.load(root / (split + '.pt'), map_location='cpu'):
            observations = [dict(image=str(Path(path).resolve()), xy=xy.tolist(), frame_id=int(frame))
                            for path, xy, frame in zip(row['image_paths'], row['gt_xy'], row['frame_ids'])]
            route = dict(name=row['name'], split=split, known_start=row['known_start'].tolist(),
                         waypoints=row['waypoints'].tolist(), observations=observations,
                         reference_provenance='Supplied static route reference; GT only for labels/scoring')
            if 'score_mask' in row:
                route['score_mask'] = row['score_mask'].tolist()
            routes.append(route)
    save_json(args.output, dict(maps=maps, routes=routes))


if __name__ == '__main__':
    main()
