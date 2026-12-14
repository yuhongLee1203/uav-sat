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
    parser=argparse.ArgumentParser(description='準備資料快取，接續指定來源權重訓練，最後測試完整Test。')
    parser.add_argument('--dataset-root',required=True)
    parser.add_argument('--checkpoint',required=True,help='訓練使用reproduction_start.pt；僅測試使用model.pt')
    parser.add_argument('--output',required=True)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
    package=Path(__file__).resolve().parent
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checkpoint=Path(args.checkpoint).resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    fingerprint=hashlib.sha256()
    for path in sorted(package.glob('*.py'))+[package/'config.json',package/'assets/dataset_manifest.json.gz',checkpoint]:
        fingerprint.update(path.name.encode());fingerprint.update(path.read_bytes())
    contract=dict(code_manifest_checkpoint_SHA256=fingerprint.hexdigest(),dataset_root=str(Path(args.dataset_root).resolve()),evaluate_only=args.evaluate_only)
    contract_path=out/'pipeline_contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text())!=contract:raise ValueError('輸出目錄屬於另一份程式／權重／資料；請換新output')
    save(contract_path,contract)
    def stage(name,script=None,arguments=None):
        done=out/(name+'.done.json')
        if done.exists():print('已完成，略過：'+name,flush=True);return
        print('開始：'+name,flush=True)
        if script is None:build_manifest(Path(args.dataset_root).resolve(),out)
        else:
            cmd=[sys.executable,'-u',str(package/script)]+arguments
            save(out/(name+'_command.json'),dict(command=cmd))
            with (out/(name+'.log')).open('w') as log:
                child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=package)
                for line in child.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                if child.wait():raise RuntimeError(name+'失敗，請查看對應log')
        save(done,dict(complete=True))
    stage('01_manifest')
    stage('02_cache','prepare.py',['--manifest',str(out/'manifest.json'),'--checkpoint',str(checkpoint),'--output',str(out/'cache')])
    tested=checkpoint
    if not args.evaluate_only:
        stage('03_train','train.py',['--data-dir',str(out/'cache'),'--checkpoint',str(checkpoint),'--output',str(out/'train')])
        tested=out/'train/latest.pt'
    stage('04_test','test.py',['--data-dir',str(out/'cache'),'--checkpoint',str(tested),'--output',str(out/'test')])
    save(out/'finished.json',dict(complete=True,test_checkpoint=str(tested),Test=json.loads((out/'test/metrics.json').read_text())))
    print('完整Test結果：'+str(out/'test/metrics.json'),flush=True)

if __name__=='__main__':main()
