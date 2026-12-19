"""Checkpoint loading, evaluation and metric aggregation shared by the CLIs."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch
from model import PaperMemory, VisualHeads
from engine import Gallery, rollout


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def state_dict(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def metrics(rows):
    errors = np.asarray([row['error_m'] for row in rows], dtype=float)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError('Evaluation requires finite errors and at least one observation')
    return dict(N=len(errors), MLE_m=float(errors.mean()),
                LSR3_pct=float(100 * (errors <= 3).mean()),
                LSR15_pct=float(100 * (errors <= 15).mean()))


class ForbiddenGroundTruth:
    def __getitem__(self, index):
        raise AssertionError('Current/future GT accessed during inference')


def predict_route(memory, visual, gallery, route, cfg, device, limit=None):
    # Only the known initial position and supplied static reference are inputs.
    inputs = {k: v for k, v in route.items() if k != 'gt_xy'}
    inputs['gt_xy'] = ForbiddenGroundTruth()
    with torch.no_grad():
        result = rollout(memory, visual, gallery, inputs, cfg, device, limit=limit)
    if any(n != result['N'] for n in result['active_counts'].values()):
        raise AssertionError('One of GRU, Kalman or final MS did not affect every frame')
    rows = []
    for index, row in enumerate(result['rows']):
        assert row['first_candidate_count'] == 18 and row['final_grid'] == 5
        assert row['previous_feedback_dim'] == 5 and row['final_regular_5x5']
        assert row['final_center_x'] == row['kalman_x']
        assert row['final_center_y'] == row['kalman_y']
        gt = route['gt_xy'][index].cpu().numpy()
        row.update(gt_x=float(gt[0]), gt_y=float(gt[1]),
                   error_m=float(np.linalg.norm(np.array([row['pred_x'], row['pred_y']]) - gt)))
        if 'score_mask' not in route or bool(route['score_mask'][index]):
            rows.append(row)
    return rows


def validate_release_checkpoint(checkpoint, payload):
    package = Path(__file__).resolve().parent
    source = json.loads((package / 'assets/training_records/release_source.json').read_text())
    summary = json.loads((package / 'assets/dataset_summary.json').read_text())
    approved = {source['model_SHA256'], source['reproduction_start_SHA256'], source['source_SHA256']}
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if digest not in approved:
        lineage = payload.get('release', {})
        if (lineage.get('model') != 'v43_5p0905' or
                lineage.get('manifest_SHA256') != summary['manifest_SHA256'] or
                lineage.get('reproduction_source_SHA256') not in approved):
            raise ValueError('權重不是目前v43發布版本或由本套件續訓的權重，請使用目前model.pt或reproduction_start.pt')
    return digest


def load_models(checkpoint, data_dir, device):
    from data import audit_release_cache
    audit_release_cache(data_dir)
    payload = torch.load(checkpoint, map_location='cpu')
    validate_release_checkpoint(checkpoint, payload)
    cfg = dict(payload['cfg'])
    memory = PaperMemory(cfg['initial_speed']).to(device)
    memory.load_state_dict(payload['memory'])
    memory.frame_window = payload.get("frame_window", 3)
    memory.eval()
    visuals, galleries = {}, {}
    for city, weights in payload['visual'].items():
        visual = VisualHeads().to(device)
        visual.load_state_dict(weights)
        visual.eval()
        gallery = Gallery(city, device, data_dir)
        gallery.embed(visual)
        visuals[city], galleries[city] = visual, gallery
    contract = Path(data_dir) / 'feature_contract.json'
    if not contract.is_file():
        raise ValueError('快取缺少backbone版本紀錄，請使用新output重新建立')
    expected = json.loads(contract.read_text())['backbone_SHA256']
    if state_hash(payload['backbone']) != expected:
        raise ValueError('Checkpoint backbone and cached descriptors do not match')
    return payload, cfg, memory, visuals, galleries


def evaluate(memory, visuals, galleries, routes, cfg, temperatures, device, limit=None):
    rows = []
    for route in routes:
        city = route['name'].split('/')[0]
        rows.extend(predict_route(memory, visuals[city], galleries[city], route,
                                  dict(cfg, temperature=temperatures.get(city, 1.)), device, limit))
    return rows


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
