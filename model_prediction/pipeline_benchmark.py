"""Independent outer wall clock and observed execution counts for raw-image localization."""
from pathlib import Path
import argparse,csv,gzip,json,os,time,hashlib,random
import numpy as np
import torch
from PIL import Image
import engine
from runtime import load_models,save_json,ForbiddenGroundTruth
from model import FrozenBackbone
from data import image_tensor,GalleryImages
from benchmark import Timer,summary
from ablation import cases

class OuterTimer(Timer):
 def begin(self,i):
  torch.cuda.synchronize();self.outer_started=time.perf_counter();super().begin(i)
 def end(self,i,xy):
  result=super().end(i,xy);elapsed=(time.perf_counter()-self.outer_started)*1000
  result['inner_IT_ms']=result['IT_ms'];result['IT_ms']=elapsed;return result

class OnlineSatellite:
 def __init__(self,dataset,net,visual):self.dataset=dataset;self.net=net;self.visual=visual;self.calls=0;self.patches=0
 def __getitem__(self,indices):
  ids=indices.detach().cpu().tolist();images=torch.stack([self.dataset[int(i)] for i in ids]).cuda()
  self.calls+=1;self.patches+=len(ids)
  return self.visual.encode_sat(self.net(images))

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset-root');p.add_argument('--checkpoint',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--scope',choices=['stored_satellite','online_satellite'],required=True);p.add_argument('--cpu',type=int,required=True);p.add_argument('--components',action='store_true');p.add_argument('--profile',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--only-case');a=p.parse_args()
 os.sched_setaffinity(0,{a.cpu});torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.manual_seed(2401)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
 s,cfg,m,vs,gs=load_models(a.checkpoint,a.data_dir,'cuda');net=FrozenBackbone().cuda();net.network.load_state_dict(s['backbone']);net.eval()
 routes=torch.load(Path(a.data_dir)/'test.pt',map_location='cpu');online={}
 for r in routes:gs[r['name'].split('/')[0]].corridor(r,cfg['corridor_m'])
 if a.scope=='online_satellite':
  if not a.dataset_root:p.error('--scope online_satellite 需要 --dataset-root，該資料夾須包含 city_rsi')
  with gzip.open(Path(__file__).parent/'assets/dataset_manifest.json.gz','rt') as f:manifest=json.load(f)
  for city,g in gs.items():
   spec=dict(manifest['maps'][city]);spec['image']=str(Path(a.dataset_root)/spec['image']);dataset=GalleryImages(spec)
   assert torch.allclose(dataset.xy,g.xy.cpu(),atol=.01,rtol=0),city
   online[city]=OnlineSatellite(dataset,net,vs[city]);g.embedding=online[city]
 counters=dict(backbone_calls=0,backbone_images=0,GRU_calls=0,Kalman_predict_calls=0,Kalman_update_calls=0,MS_calls=0)
 def cnn_hook(module,args,result):counters['backbone_calls']+=1;counters['backbone_images']+=int(args[0].shape[0])
 def gru_hook(module,args,result):counters['GRU_calls']+=1
 net.register_forward_hook(cnn_hook);m.gru.register_forward_hook(gru_hook)
 for method,key in [('predict','Kalman_predict_calls'),('update','Kalman_update_calls')]:
  original=getattr(engine.CovarianceKalman,method)
  def wrapper(self,*args,_original=original,_key=key,**kwargs):counters[_key]+=1;return _original(self,*args,**kwargs)
  setattr(engine.CovarianceKalman,method,wrapper)
 original_ms=engine.mean_shift
 def ms(*args,**kwargs):counters['MS_calls']+=1;return original_ms(*args,**kwargs)
 engine.mean_shift=ms
 x=image_tensor(Image.open(routes[0]['image_paths'][0])).unsqueeze(0).cuda()
 with torch.no_grad():
  for _ in range(50):net(x)
  r=routes[0];c=r['name'].split('/')[0];rr={k:v for k,v in r.items() if k!='gt_xy'};rr['gt_xy']=ForbiddenGroundTruth();timer=OuterTimer(net,'jpeg',False)
  engine.rollout(m,vs[c],gs[c],rr,dict(cfg,temperature=s['temperatures'][c],_benchmark=timer),'cuda',limit=20)
 torch.cuda.synchronize();initialization_ms=(time.perf_counter()-started)*1000
 names=list(cases())
 if a.components:names=['components_000','components_100','components_010','components_001','components_011','components_101','components_110','full']
 if a.only_case:names=[a.only_case]
 random.Random(5151).shuffle(names)
 protocol=dict(scope=a.scope,checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),physical_GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),cpu=a.cpu,precision='FP32, TF32 off',query_batch=1,satellite_candidate_batch='selected first and final candidate sets encoded separately in batches' if online else 'offline backbone and projection cache',satellite_images='raw reference maps already open in RAM; each selected crop/preprocess/H2D/CNN/MLP inside frame timer' if online else 'precomputed descriptors',timer='outer wall clock immediately before JPEG processing through CPU XY; also independent enclosing full-route wall clock including state initialization and loop overhead',initialization_and_warmup_ms=initialization_ms,profile=a.profile,limit_per_route=a.limit,expected_full_observations=1482,scope_exclusions='model load, static map acquisition, file CSV/metrics; static route geometry once prepared; no query feature cache')
 save_json(out/'PROTOCOL.json',protocol);results={}
 for ni,name in enumerate(names):
  dest=out/name;dest.mkdir(exist_ok=True)
  save_json(out/'STATUS.json',dict(case=name,completed=ni,total=len(names)))
  conf=dict(cfg,**cases()[name]);m.frame_window=conf.get('frame_window',3);tm=OuterTimer(net,'jpeg',a.profile);rows=[];wall=[]
  for key in counters:counters[key]=0
  for value in online.values():value.calls=value.patches=0
  for r in routes:
   c=r['name'].split('/')[0];rr={k:v for k,v in r.items() if k!='gt_xy'};rr['gt_xy']=ForbiddenGroundTruth();torch.cuda.synchronize();t=time.perf_counter()
   with torch.no_grad():result=engine.rollout(m,vs[c],gs[c],rr,dict(conf,temperature=s['temperatures'][c],_benchmark=tm),'cuda',limit=a.limit)
   torch.cuda.synchronize();wall.append(dict(route=r['name'],N=len(result['rows']),wall_ms=(time.perf_counter()-t)*1000));rows.extend(result['rows'])
  N=len(rows);assert N==(sum(min(a.limit,len(r['frame_ids'])) for r in routes) if a.limit else 1482);assert tm.encodes==N
  usegru=conf.get('use_gru',True);usekf=conf.get('use_kalman',True);useref=conf.get('use_refine',True)
  assert counters['GRU_calls']==(N if usegru else 0),(name,counters,conf)
  assert counters['Kalman_update_calls']==(N if usekf else 0),(name,counters,conf)
  expected_sat_calls=(2 if useref else 1)*N if online else 0
  assert counters['backbone_calls']==N+expected_sat_calls,(name,counters,conf)
  value=dict(summary(rows),whole_route_ms_per_frame=sum(w['wall_ms'] for w in wall)/N,inner_frame_mean_ms=float(np.mean([r['inner_IT_ms'] for r in rows])),query_backbone_calls=tm.encodes,counters=dict(counters),satellite_backbone_batches=sum(o.calls for o in online.values()),satellite_patch_images=sum(o.patches for o in online.values()),route_wall=wall,route_setup=tm.setups,configuration=cases()[name])
  if a.profile:
   keys=set(rows[0])-{'route','frame_id','IT_ms','inner_IT_ms','pred_x','pred_y'};value['stages_ms']={k:float(np.mean([r.get(k,0.) for r in rows])) for k in keys}
  with (dest/'per_frame.csv').open('w') as f:
   keys=list(dict.fromkeys(k for r in rows for k in r));writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)
  save_json(dest/'metrics.json',value);results[name]=value;save_json(out/'RESULTS.json',results);print(name,json.dumps(value),flush=True)
 save_json(out/'STATUS.json',dict(state='complete',completed=len(results),total=len(names)))
 save_json(out/'FINISHED.json',dict(complete=True,variants=len(results),elapsed_s=time.perf_counter()-started))
if __name__=='__main__':main()
