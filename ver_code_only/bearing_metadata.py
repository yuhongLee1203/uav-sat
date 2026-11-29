"""Convert official Bearing-UAV metadata to a metric point pool for route assembly.

Official pixel formula: x=block_x*256+256+x_norm*128 (and similarly y).
This exports image positions; it does not claim metadata row order is a flight.
Assign route_id/role/frame_id in a route CSV before reconstruct_routes.py.
"""
from pathlib import Path
import argparse
import csv
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--dataset-root', required=True, help='The Bearing_UAV_90K directory')
    parser.add_argument('--maps', required=True, help='City map configuration with metric pixel origins')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.dataset_root).resolve()
    maps = json.loads(Path(args.maps).read_text())
    with Path(args.metadata).open() as source, Path(args.output).open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=['city', 'image', 'x_m', 'y_m', 'source_index'])
        writer.writeheader()
        for index, row in enumerate(csv.DictReader(source)):
            raw = row['target_path'].replace('\\', '/')
            parts = Path(raw).parts
            city = next((name for name in maps if name in parts), None)
            if city is None:
                continue
            path = root / Path(*parts[parts.index(city):])
            if not path.is_file():
                raise FileNotFoundError(path)
            px = float(row['block_x']) * 256 + 256 + float(row['x_norm']) * 128
            py = float(row['block_y']) * 256 + 256 + float(row['y_norm']) * 128
            origin = maps[city]['pixel_origin_xy']
            mpp = float(maps[city]['mpp'])
            writer.writerow(dict(city=city, image=str(path), x_m=float(origin[0]) + px * mpp,
                                 y_m=float(origin[1]) - py * mpp, source_index=index))


if __name__ == '__main__':
    main()
