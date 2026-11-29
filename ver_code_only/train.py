"""Two-round A-D visual/temporal training, with validation-only checkpoint selection."""
from pathlib import Path
import argparse
import json
import random
import time
import numpy as np
import torch
from data import audit_cached_splits
from engine import Gallery, rollout, visual_epoch
from model import PaperMemory, VisualHeads
from runtime import evaluate, metrics, save_json, state_dict, state_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'configs/paper.json'))
    parser.add_argument('--resume', help='Compatible external checkpoint; no weights are bundled')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true', help='One short Train/Val pass; no Test inference')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2401)
    random.seed(2401)
    np.random.seed(2401)
    cfg = json.loads(Path(args.config).read_text())
    data_dir, output = Path(args.data_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    audit = audit_cached_splits(data_dir)
    save_json(output / 'split_audit.json', audit)
    train = torch.load(data_dir / 'train.pt', map_location='cpu')
    val = torch.load(data_dir / 'val.pt', map_location='cpu')
    if not train or not val:
        raise ValueError('Nonempty Train and Val splits are required')
    source = torch.load(args.resume, map_location='cpu') if args.resume else None
    backbone = source['backbone'] if source else torch.load(data_dir / 'backbone.pt', map_location='cpu')
    contract_path = data_dir / 'feature_contract.json'
    if contract_path.exists():
        contract = json.loads(contract_path.read_text())
        assert state_hash(backbone) == contract['backbone_SHA256']
    else:
        contract = dict(backbone_SHA256=state_hash(backbone), shared_backbone=True)
    cities = sorted({route['name'].split('/')[0] for route in train})
    memory = PaperMemory(cfg['initial_speed']).to(args.device)
    if source:
        memory.load_state_dict(source['memory'])
    visuals, galleries = {}, {}
    for city in cities:
        visual = VisualHeads().to(args.device)
        if source:
            visual.load_state_dict(source['visual'][city])
        gallery = Gallery(city, args.device, data_dir)
        gallery.embed(visual)
        visuals[city], galleries[city] = visual, gallery
    temperatures = cfg['temperatures']
    history = []
    started = time.time()

    def validation():
        memory.eval()
        for city in cities:
            visuals[city].eval()
            galleries[city].embed(visuals[city])
        routes = val[:1] if args.smoke else val
        rows = evaluate(memory, visuals, galleries, routes, cfg, temperatures, args.device,
                        limit=12 if args.smoke else None)
        return metrics(rows)

    best = validation()['MLE_m']

    def payload():
        return dict(memory=state_dict(memory), visual={c: state_dict(v) for c, v in visuals.items()},
                    backbone=backbone, backbone_feature_contract=contract, cfg=cfg,
                    temperatures=temperatures, Val_MLE_m=best,
                    architecture='shared_MobileNetV3Small_576_six128_GRU256_heads2_2_4_1_prev5',
                    Train_Test_overlap_N=0, history=history)

    torch.save(payload(), output / 'best.pt')
    temporal_optimizer = torch.optim.AdamW(memory.parameters(), lr=cfg['temporal_lr'],
                                           weight_decay=cfg['weight_decay'])
    for round_index in range(1 if args.smoke else cfg['rounds']):
        for city in cities:
            city_routes = [r for r in train if r['name'].split('/')[0] == city]
            visual = visuals[city]
            visual.requires_grad_(True)
            optimizer = torch.optim.AdamW(visual.parameters(), lr=cfg['visual_lr'],
                                           weight_decay=cfg['weight_decay'])
            for epoch in range(1 if args.smoke else cfg['visual_epochs']):
                loss = visual_epoch(visual, galleries[city], city_routes[:1] if args.smoke else city_routes,
                                    optimizer, dict(cfg, temperature=temperatures[city]), args.device,
                                    seed=2401 + round_index * 100 + epoch)
                score = validation()['MLE_m']
                history.append(dict(phase='visual', round=round_index + 1, city=city,
                                    epoch=epoch + 1, loss=loss, Val_MLE_m=score))
                if score < best:
                    best = score
                    torch.save(payload(), output / 'best.pt')
            visual.requires_grad_(False)
            visual.eval()
            galleries[city].embed(visual)
            stale, visit_best = 0, float('inf')
            for epoch in range(1 if args.smoke else cfg['temporal_epochs']):
                routes = list(city_routes[:1] if args.smoke else city_routes)
                random.shuffle(routes)
                losses = []
                for route in routes:
                    result = rollout(memory, visual, galleries[city], route,
                                     dict(cfg, temperature=temperatures[city]), args.device,
                                     temporal_optimizer, limit=36 if args.smoke else None)
                    losses.append(result['loss'])
                score = validation()['MLE_m']
                history.append(dict(phase='temporal', round=round_index + 1, city=city,
                                    epoch=epoch + 1, loss=float(np.mean(losses)), Val_MLE_m=score))
                if score < best:
                    best = score
                    torch.save(payload(), output / 'best.pt')
                torch.save(dict(payload(), optimizer=temporal_optimizer.state_dict()), output / 'latest.pt')
                save_json(output / 'history.json', history)
                print(history[-1], flush=True)
                stale = stale + 1 if score >= visit_best else 0
                visit_best = min(visit_best, score)
                if stale >= cfg['early_stop_patience']:
                    break
    save_json(output / 'finished.json', dict(complete=True, seconds=time.time() - started,
                                            best_Val_MLE_m=best, Test_used_for_selection=False))


if __name__ == '__main__':
    main()
