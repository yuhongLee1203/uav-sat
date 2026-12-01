"""匯出、加入訓練路徑或對應資料清單；不啟動GPU訓練。"""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
from pipeline import build_manifest


def load(path):
    with (gzip.open if Path(path).suffix=='.gz' else open)(path,'rt',encoding='utf-8') as f:return json.load(f)


def save(path,m):
    for split in ['train','val','test']:
        routes=[r for r in m['routes'] if r['split']==split]
        m['counts'][split]=dict(routes=len(routes),observations=sum(len(r['observations']) for r in routes),scored_observations=sum(sum(r.get('score_mask',[True]*len(r['observations']))) for r in routes))
    m['visual_train_N']=len(m['visual_train']);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(m,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='action',required=True)
    a=sp.add_parser('export');a.add_argument('--output',required=True)
    a=sp.add_parser('resolve');a.add_argument('--dataset-root',required=True);a.add_argument('--output',required=True);a.add_argument('--manifest-file')
    a=sp.add_parser('add-train');a.add_argument('--input',required=True);a.add_argument('--output',required=True);a.add_argument('--dataset-root',required=True);a.add_argument('--city',required=True);a.add_argument('--name',required=True);a.add_argument('--csv',required=True);a.add_argument('--waypoints',required=True)
    args=p.parse_args()
    if args.action=='export':save(args.output,load(Path(__file__).parent/'assets/dataset_manifest.json.gz'));return
    dataset=Path(args.dataset_root).resolve()
    if args.action=='resolve':
        out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
        if dataset==out or dataset in out.parents:raise ValueError('output請放在dataset以外')
        build_manifest(dataset,out,args.manifest_file);return
    m=load(args.input)
    if args.city not in m['maps']:raise ValueError('city不存在於參考地圖')
    if any(r['name']==args.name for r in m['routes']):raise ValueError('序列name已存在')
    if not args.name.startswith(args.city+'/'):raise ValueError('name需以city/開頭')
    forbidden={m['image_sha256'][row['image']] for r in m['routes'] if r['split']!='train' for i,row in enumerate(r['observations']) if r.get('score_mask',[True]*len(r['observations']))[i]}
    observations=[];last=None
    for row in csv.DictReader(Path(args.csv).open()):
        rel=Path(row['image'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('image需是dataset內相對路徑')
        frame=int(row['frame_id'])
        if last is not None and frame<=last:raise ValueError('CSV frame_id須依時間嚴格遞增')
        last=frame;path=dataset/rel;digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in forbidden:raise ValueError('新增Train影像與Test或Val評分影像內容重疊：'+str(rel))
        item=dict(image=rel.as_posix(),xy=[float(row['x']),float(row['y'])],frame_id=frame);observations.append(item);m['image_sha256'][rel.as_posix()]=digest
    if not observations:raise ValueError('CSV沒有觀測')
    wp=json.loads(Path(args.waypoints).read_text());wp=wp['waypoints'] if isinstance(wp,dict) else wp
    if len(wp)<2 or any(len(v)!=2 for v in wp):raise ValueError('waypoints需至少兩個[x,y]公尺座標')
    m['routes'].append(dict(name=args.name,split='train',known_start=observations[0]['xy'],waypoints=wp,observations=observations))
    visual={r['image']:r for r in m['visual_train']}
    for row in observations:visual[row['image']]=dict(city=args.city,image=row['image'],xy=row['xy'])
    m['visual_train']=list(visual.values());save(args.output,m)
    print('已加入Train：%s，%d筆；原Test清單保留。'%(args.name,len(observations)))


if __name__=='__main__':main()
