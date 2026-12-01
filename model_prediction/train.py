"""固定流程：接續共享視覺訓練後的權重，訓練完整時序模型。"""
from pathlib import Path
import argparse
import json
import random
import time
import numpy as np
import torch
from data import audit_cached_splits
from engine import Gallery, rollout
from model import PaperMemory, VisualHeads
from runtime import evaluate, metrics, save_json, state_dict, state_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true', help='僅檢查短段 Train/Val 執行，不產生正式結果')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2401)
    random.seed(2401)
    np.random.seed(2401)
    cfg = json.loads((Path(__file__).parent / 'config.json').read_text())
    data_dir, output = Path(args.data_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'split_audit.json', audit_cached_splits(data_dir))
    train = torch.load(data_dir / 'train.pt', map_location='cpu')
    val = torch.load(data_dir / 'val.pt', map_location='cpu')
    if not train or not val:
        raise ValueError('Nonempty Train and Val splits are required')
    source = torch.load(args.checkpoint, map_location='cpu')
    backbone = source['backbone']
    contract = json.loads((data_dir / 'feature_contract.json').read_text())
    if state_hash(backbone) != contract['backbone_SHA256']:
        raise ValueError('Checkpoint backbone and cached descriptors do not match')
    cities = sorted({route['name'].split('/')[0] for route in train})
    memory = PaperMemory(cfg['initial_speed']).to(args.device)
    memory.load_state_dict(source['memory'])
    visuals, galleries = {}, {}
    for city in cities:
        visual = VisualHeads().to(args.device)
        visual.load_state_dict(source['visual'][city])
        visual.requires_grad_(False)
        visual.eval()
        gallery = Gallery(city, args.device, data_dir)
        gallery.embed(visual)
        visuals[city], galleries[city] = visual, gallery
    temperatures = cfg['temperatures']
    history = []
    started = time.time()
    anchor = None

    def validation():
        nonlocal anchor
        groups = {}
        for route in (val[:1] if args.smoke else val):
            group = 'context' if 'score_mask' in route else 'short'
            rows = evaluate(memory, visuals, galleries, [route], cfg, temperatures, args.device,
                            limit=12 if args.smoke else None)
            groups.setdefault(group, []).extend(rows)
        details = {key: metrics(rows)['MLE_m'] for key, rows in groups.items()}
        combined = metrics([row for rows in groups.values() for row in rows])['MLE_m']
        if anchor is None:
            anchor = dict(details)
        score = max(details[key] / max(anchor[key], 1e-12) for key in details)
        return score, combined, details

    best, best_mle, best_details = validation()
    selected_epoch = 0

    def payload():
        return dict(memory=state_dict(memory), visual={c: state_dict(v) for c, v in visuals.items()},
                    backbone=backbone, backbone_feature_contract=contract, cfg=cfg,
                    temperatures=temperatures, Val_MLE_m=best_mle, Val_selection_score=best,
                    Val_components=best_details, Val_baseline_components=anchor,
                    selected_epoch=selected_epoch,
                    architecture='shared_MobileNetV3Small_576_six128_GRU256_heads2_2_4_1_prev5',
                    Train_Test_overlap_N=0, history=history)

    torch.save(payload(), output / 'best.pt')
    optimizer = torch.optim.AdamW(memory.parameters(), lr=cfg['temporal_lr'],
                                 weight_decay=cfg['weight_decay'])
    stale, progress_best = 0, best
    for epoch in range(1 if args.smoke else cfg['temporal_epochs']):
        routes = list(train[:1] if args.smoke else train)
        random.shuffle(routes)
        losses = []
        for route in routes:
            city = route['name'].split('/')[0]
            result = rollout(memory, visuals[city], galleries[city], route,
                             dict(cfg, temperature=temperatures[city]), args.device,
                             optimizer, limit=36 if args.smoke else None)
            losses.append(result['loss'])
        score, mle, details = validation()
        history.append(dict(phase='temporal', epoch=epoch + 1, loss=float(np.mean(losses)),
                            Val_MLE_m=mle, Val_selection_score=score, Val_components=details))
        if score < best:
            best, best_mle, best_details, selected_epoch = score, mle, details, epoch + 1
            torch.save(payload(), output / 'best.pt')
        torch.save(dict(payload(), memory=state_dict(memory), optimizer=optimizer.state_dict(),
                        latest_epoch=epoch + 1), output / 'latest.pt')
        save_json(output / 'history.json', history)
        print(history[-1], flush=True)
        stale = stale + 1 if score >= progress_best else 0
        progress_best = min(progress_best, score)
        if epoch + 1 >= cfg['early_stop_min_epochs'] and stale >= cfg['early_stop_patience']:
            break
    save_json(output / 'finished.json', dict(complete=True, seconds=time.time() - started,
                                            best_Val_MLE_m=best_mle, Test_used_for_selection=False))


if __name__ == '__main__':
    main()
