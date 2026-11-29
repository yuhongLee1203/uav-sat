"""Validation-only numerical calibration; Test is never loaded by this script."""
from pathlib import Path
import argparse
import copy
import torch
from runtime import load_models, evaluate, metrics, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--variance-scales', type=float, nargs='+', default=[.5, 1., 2.])
    parser.add_argument('--temperature-factors', type=float, nargs='+', default=[.5, 1., 2.])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    payload, cfg, memory, visuals, galleries = load_models(args.checkpoint, args.data_dir, args.device)
    routes = torch.load(Path(args.data_dir) / 'val.pt', map_location='cpu')
    baseline = metrics(evaluate(memory, visuals, galleries, routes, cfg,
                                payload['temperatures'], args.device))['MLE_m']
    best, chosen, probes = baseline, copy.deepcopy(payload), []
    for scale in args.variance_scales:
        for factor in args.temperature_factors:
            candidate = dict(cfg, variance_scale=cfg.get('variance_scale', 1.) * scale,
                             final_temperature=cfg.get('final_temperature', 1.) * factor)
            temperatures = {c: t * factor for c, t in payload['temperatures'].items()}
            result = metrics(evaluate(memory, visuals, galleries, routes, candidate,
                                      temperatures, args.device))
            probes.append(dict(variance_factor=scale, temperature_factor=factor, metrics=result))
            if result['MLE_m'] < best:
                best = result['MLE_m']
                chosen = dict(payload, cfg=candidate, temperatures=temperatures)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    chosen['calibration'] = dict(selection='Val only', probes=probes, baseline_Val_MLE_m=baseline)
    torch.save(chosen, output)
    save_json(str(output) + '.json', chosen['calibration'])


if __name__ == '__main__':
    main()
