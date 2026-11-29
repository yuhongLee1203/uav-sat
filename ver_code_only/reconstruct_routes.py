"""Build ordered-route manifests and paper 70/15 splits with guard gaps.

CSV columns: city,route_id,role,image,x_m,y_m,frame_id.
role is 'train' (one route per city) or 'test' (two routes per city).
Coordinates must already be meters in the map's East/North coordinate frame.
Annotations establish offline static waypoint references, explicitly recorded.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import numpy as np
from runtime import save_json


def simplify(points, tolerance=3.):
    points = np.asarray(points, dtype=float)
    if len(points) <= 2:
        return points.tolist()
    delta = points[-1] - points[0]
    fraction = np.clip(((points - points[0]) @ delta) / max(float(delta @ delta), 1e-12), 0, 1)
    distance = np.linalg.norm(points - (points[0] + fraction[:, None] * delta), axis=1)
    index = int(distance.argmax())
    if distance[index] <= tolerance:
        return points[[0, -1]].tolist()
    return simplify(points[:index + 1], tolerance)[:-1] + simplify(points[index:], tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--maps', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--guard-gap', type=int, default=3)
    parser.add_argument('--waypoint-deviation-m', type=float, default=3.)
    args = parser.parse_args()
    if args.guard_gap < 1:
        raise ValueError('Paper split requires a positive guard gap')
    groups = defaultdict(list)
    with Path(args.csv).open() as stream:
        for row in csv.DictReader(stream):
            groups[row['city'], row['route_id'], row['role']].append(row)
    cities = {city for city, _, _ in groups}
    for city in cities:
        roles = [role for c, _, role in groups if c == city]
        if roles.count('train') != 1 or roles.count('test') != 2:
            raise ValueError('Paper split requires one training route and two test routes per city')
    routes = []
    for (city, route_id, role), rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row['frame_id']))
        n = len(rows)
        sections = [('test', 0, n)] if role == 'test' else [
            ('train', 0, int(.70 * n)),
            ('val', int(.70 * n) + args.guard_gap, int(.85 * n) - args.guard_gap)]
        for split, lo, hi in sections:
            selected = rows[lo:hi]
            if len(selected) < 2:
                raise ValueError('Route too short for this guard gap')
            points = [[float(row['x_m']), float(row['y_m'])] for row in selected]
            routes.append(dict(name=city + '/' + route_id + '_' + split, split=split,
                               known_start=points[0], waypoints=simplify(points, args.waypoint_deviation_m),
                               observations=[dict(image=str(Path(row['image']).resolve()),
                                                  xy=xy, frame_id=int(row['frame_id']))
                                             for row, xy in zip(selected, points)],
                               reference_provenance='Offline annotation-derived static waypoints',
                               source_frame_interval=[lo, hi]))
    save_json(args.output, dict(maps=json.loads(Path(args.maps).read_text()), routes=routes,
                               split_policy=dict(train_fraction=.70, val_fraction=.15,
                                                 guard_gap=args.guard_gap, unused_tail_fraction=.15)))


if __name__ == '__main__':
    main()
