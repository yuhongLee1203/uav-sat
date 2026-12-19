"""匯出目前v43資料清單，或核對資料集後對應實際影像路徑。"""
from pathlib import Path
import argparse
import json
from data import release_manifest
from pipeline import build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    export = commands.add_parser('export')
    export.add_argument('--output', required=True)
    resolve = commands.add_parser('resolve')
    resolve.add_argument('--dataset-root', required=True)
    resolve.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.action == 'export':
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(release_manifest(), ensure_ascii=False, indent=2), encoding='utf-8')
        return
    dataset = Path(args.dataset_root).resolve()
    output = Path(args.output).resolve()
    if dataset == output or dataset in output.parents:
        raise ValueError('output請放在dataset以外')
    output.mkdir(parents=True, exist_ok=True)
    build_manifest(dataset, output)


if __name__ == '__main__':
    main()
