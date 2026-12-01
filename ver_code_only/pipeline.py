"""讀取附帶資料清單，自動執行初始化、訓練、驗證與測試。"""
from pathlib import Path
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def build_manifest(dataset, output, manifest_file=None):
    package = Path(__file__).resolve().parent
    source = Path(manifest_file) if manifest_file else package / 'assets/dataset_manifest.json.gz'
    opener = gzip.open if source.suffix == '.gz' else open
    with opener(source, 'rt', encoding='utf-8') as stream:
        manifest = json.load(stream)
    counts = {}
    for split in ['train', 'val', 'test']:
        routes = [r for r in manifest['routes'] if r['split'] == split]
        for route in routes:
            if 'score_mask' in route and len(route['score_mask']) != len(route['observations']):
                raise ValueError('score_mask長度與影格數不同：' + route['name'])
        counts[split] = dict(routes=len(routes), observations=sum(len(r['observations']) for r in routes),
                             scored_observations=sum(sum(r.get('score_mask', [True] * len(r['observations']))) for r in routes))
    manifest['counts'] = counts
    manifest['visual_train_N'] = len(manifest['visual_train'])
    expected = manifest.pop('image_sha256')
    absent = [name for name in expected if not (dataset / name).is_file()]
    if absent:
        save(output / 'missing_dataset_files.json', absent)
        raise FileNotFoundError('資料集缺少 %d 個檔案；請查看 %s。資料集根目錄應包含 citya～cityd 與 city_rsi。'
                                % (len(absent), output / 'missing_dataset_files.json'))
    def check(item):
        name, digest = item
        actual = hashlib.sha256((dataset / name).read_bytes()).hexdigest()
        return name if actual != digest else None
    mismatched = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for index, result in enumerate(executor.map(check, expected.items())):
            if result is not None:
                mismatched.append(result)
            if (index + 1) % 10000 == 0:
                print('資料檔案核對：%d/%d' % (index + 1, len(expected)), flush=True)
    if mismatched:
        save(output / 'mismatched_dataset_files.json', mismatched)
        raise ValueError('資料集影像與附帶清單不相符；請查看 mismatched_dataset_files.json')
    def resolve(name):
        value = Path(name)
        if value.is_absolute() or '..' in value.parts:
            raise ValueError('資料清單必須使用資料集內的相對路徑')
        return str(dataset / value)
    for spec in manifest['maps'].values():
        spec['image'] = resolve(spec['image'])
    for route in manifest['routes']:
        for observation in route['observations']:
            observation['image'] = resolve(observation['image'])
    for observation in manifest['visual_train']:
        observation['image'] = resolve(observation['image'])
    save(output / 'manifest.json', manifest)
    save(output / 'dataset_check.json', dict(complete=True, dataset_root=str(dataset), verified_files=len(expected),
                                            counts=manifest['counts'], visual_train_N=manifest['visual_train_N']))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--manifest-file', help='自行編輯的可攜式資料清單JSON；預設使用附帶清單')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('找不到指定的 CUDA GPU；請確認 NVIDIA 驅動、PyTorch 與 --gpu 編號')
    package = Path(__file__).resolve().parent
    dataset = Path(args.dataset_root).resolve()
    output = Path(args.output).resolve()
    if not dataset.is_dir():
        raise FileNotFoundError('找不到資料集目錄：' + str(dataset))
    if output == dataset or dataset in output.parents:
        raise ValueError('輸出資料夾請放在資料集外，避免修改原始資料')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signature = hashlib.sha256()
    for path in sorted(package.glob('*.py')) + [package / 'config.json', package / 'requirements.txt', package / 'assets/dataset_manifest.json.gz']:
        signature.update(path.name.encode())
        signature.update(path.read_bytes())
    if args.manifest_file:
        signature.update(Path(args.manifest_file).read_bytes())
    identity = dict(code_and_data_SHA256=signature.hexdigest(), dataset_root=str(dataset))
    contract = output / 'pipeline_contract.json'
    if contract.exists() and json.loads(contract.read_text()) != identity:
        raise ValueError('輸出資料夾包含不同程式／資料設定；請指定新的 --output')
    save(contract, identity)
    os.environ['TORCH_HOME'] = str(output / 'torch_cache')
    stages = output / 'stages'
    stages.mkdir(exist_ok=True)
    started = time.time()

    required = {
        '01_dataset': ['manifest.json', 'dataset_check.json'],
        '02_initialize': ['initial.pt'],
        '03_visual_training': ['visual.pt', 'visual.pt.json'],
        '04_feature_cache': ['cache/feature_contract.json', 'cache/backbone.pt'] +
            ['cache/' + name + '.pt' for name in ['train', 'val', 'test', 'citya_gallery', 'cityb_gallery', 'cityc_gallery', 'cityd_gallery']],
        '05_temporal_training': ['train/best.pt', 'train/finished.json'],
        '06_val': ['val/metrics.json', 'val/per_frame.csv'],
        '07_test': ['test/metrics.json', 'test/per_frame.csv'],
    }

    def step(name, script=None, arguments=None):
        marker = stages / (name + '.json')
        if marker.exists() and json.loads(marker.read_text()).get('complete') and all((output / name).is_file() for name in required[name]):
            print('已完成，略過：' + name, flush=True)
            return
        save(output / 'status.json', dict(stage=name, complete=False, elapsed_s=time.time() - started))
        print('開始：' + name, flush=True)
        if script is None:
            build_manifest(dataset, output, args.manifest_file)
        else:
            command = [sys.executable, '-u', str(package / script)] + arguments
            save(stages / (name + '_command.json'), dict(command=command))
            with (stages / (name + '.log')).open('w') as log:
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, cwd=str(package))
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = proc.wait()
            if code:
                raise RuntimeError('%s 執行失敗（exit %s），請查看 %s' % (name, code, stages / (name + '.log')))
        save(marker, dict(complete=True))

    try:
        step('01_dataset')
        step('02_initialize', 'initialize.py', ['--output', str(output / 'initial.pt')])
        step('03_visual_training', 'finetune_backbone.py', ['--manifest', str(output / 'manifest.json'),
             '--checkpoint', str(output / 'initial.pt'), '--output', str(output / 'visual.pt'), '--device', 'cuda'])
        step('04_feature_cache', 'prepare.py', ['--manifest', str(output / 'manifest.json'),
             '--checkpoint', str(output / 'visual.pt'), '--output', str(output / 'cache'), '--device', 'cuda'])
        step('05_temporal_training', 'train.py', ['--data-dir', str(output / 'cache'),
             '--checkpoint', str(output / 'visual.pt'), '--output', str(output / 'train'), '--device', 'cuda'])
        for split, index in [('val', '06'), ('test', '07')]:
            step(index + '_' + split, 'validate.py' if split == 'val' else 'test.py',
                 ['--data-dir', str(output / 'cache'), '--checkpoint', str(output / 'train/best.pt'),
                  '--output', str(output / split), '--device', 'cuda'])
        val = json.loads((output / 'val/metrics.json').read_text())
        test = json.loads((output / 'test/metrics.json').read_text())
        expected = json.loads((output / 'dataset_check.json').read_text())['counts']
        for row in [val, test]:
            if row['N'] != expected[row['split']]['scored_observations']:
                raise AssertionError('評估觀測數與附帶資料清單不一致')
        with (output / 'results.md').open('w') as stream:
            stream.write('| Split | N | LSR@3 (%) | LSR@15 (%) | MLE (m) |\n|---|---:|---:|---:|---:|\n')
            for row in [val, test]:
                stream.write('|%s|%d|%.2f|%.2f|%.4f|\n' % (row['split'], row['N'], row['LSR3_pct'], row['LSR15_pct'], row['MLE_m']))
        save(output / 'status.json', dict(stage='complete', complete=True, elapsed_s=time.time() - started))
        print('訓練／驗證／測試全部完成：' + str(output / 'results.md'), flush=True)
    except BaseException as error:
        save(output / 'failure.json', dict(error=str(error), elapsed_s=time.time() - started))
        raise


if __name__ == '__main__':
    main()
