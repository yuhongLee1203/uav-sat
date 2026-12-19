"""Evaluate complete ordered routes; GT is accessed only after model inference."""
from pathlib import Path
import argparse
import torch
from runtime import load_models, evaluate, metrics, save_json, write_rows


def main(default_split='test'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default=default_split)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, help='Debug limit per route; omit for full evaluation')
    args = parser.parse_args()
    torch.set_num_threads(1)
    payload, cfg, memory, visuals, galleries = load_models(args.checkpoint, args.data_dir, args.device)
    routes = torch.load(Path(args.data_dir) / (args.split + '.pt'), map_location='cpu')
    rows = evaluate(memory, visuals, galleries, routes, cfg, payload['temperatures'], args.device, args.limit)
    summary = dict(metrics(rows), split=args.split, checkpoint=str(Path(args.checkpoint).resolve()),
                   current_GT_input=False, final_grid=5, previous_information_dim=5)
    output = Path(args.output)
    write_rows(output / 'per_frame.csv', rows)
    save_json(output / 'metrics.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
