from pathlib import Path
import argparse,time,json,csv,hashlib,random,os
import numpy as np,torch
from PIL import Image
from runtime import load_models,save_json,ForbiddenGroundTruth
from engine import rollout
from model import FrozenBackbone
from data import image_tensor
from ablation import cases
O=Path(__file__).resolve().parent
WEIGHT=None
DATA=None
class Timer:
 def __init__(self,backbone,mode,profile=False,images=None):self.net=backbone;self.mode=mode;self.profile=profile;self.images=images or {};self.setups=[];self.encodes=0
 def route_enter(self,route):
  torch.cuda.synchronize();self.route=route;self.setup_started=time.perf_counter()
 def begin(self,i):
  torch.cuda.synchronize();now=time.perf_counter()
  if i==0:self.setups.append(dict(route=self.route['name'],setup_ms=(now-self.setup_started)*1000))
  self.started=now;self.last=now;self.stages={}
 def mark(self,name):
  if self.profile:
   torch.cuda.synchronize();now=time.perf_counter();self.stages[name]=(now-self.last)*1000;self.last=now
 def encode_query(self,i):
  if self.mode=='jpeg':
   with Image.open(self.route['image_paths'][i]) as im:x=image_tensor(im).unsqueeze(0).cuda(non_blocking=False)
  else:x=self.images[self.route['name']][i:i+1]
  self.mark('input_decode_H2D');self.encodes+=1;return self.net(x)[0]
 def end(self,i,xy):
  cpu=xy.detach().cpu().numpy().copy();torch.cuda.synchronize();now=time.perf_counter();elapsed=(now-self.started)*1000
  if self.profile:self.stages['feedback_and_CPU_XY']=(now-self.last)*1000
  return dict(route=self.route['name'],frame_id=int(self.route['frame_ids'][i]),IT_ms=elapsed,pred_x=float(cpu[0]),pred_y=float(cpu[1]),**self.stages)

def summary(rows):
 e=np.array([r['IT_ms'] for r in rows]);return dict(N=len(e),mean_ms=float(e.mean()),median_ms=float(np.median(e)),p90_ms=float(np.quantile(e,.9)),p95_ms=float(np.quantile(e,.95)),std_ms=float(e.std()),FPS=float(1000/e.mean()))
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--mode',choices=['jpeg','gpu_tensor'],default='jpeg');p.add_argument('--output',required=True);p.add_argument('--profile',action='store_true');p.add_argument('--repeat',type=int,default=1);p.add_argument('--core',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--cpu',type=int);p.add_argument('--only-case',choices=list(cases()));p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
 if not 0 <= a.shard < a.shards:p.error('Require 0 <= shard < shards')
 global WEIGHT,DATA
 WEIGHT=Path(a.checkpoint);DATA=Path(a.data_dir)
 if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=True;torch.manual_seed(2401)
 D=Path(a.output);D.mkdir(parents=True,exist_ok=True);started=time.time();s,cfg,m,vs,gs=load_models(WEIGHT,DATA,'cuda');net=FrozenBackbone().cuda();net.network.load_state_dict(s['backbone']);net.eval();routes=torch.load(DATA/'test.pt',map_location='cpu')
 if a.smoke:routes=routes[:1]
 prep=time.time()
 for r in routes:gs[r['name'].split('/')[0]].corridor(r,cfg['corridor_m'])
 images={}
 if a.mode=='gpu_tensor':
  for r in routes:
   n=min(12,len(r['image_paths'])) if a.smoke else len(r['image_paths']);images[r['name']]=torch.stack([image_tensor(Image.open(x)) for x in r['image_paths'][:n]]).cuda()
 # Warm the actual query network, not the recurrent state of a scored route.
 x=image_tensor(Image.open(routes[0]['image_paths'][0])).unsqueeze(0).cuda()
 with torch.no_grad():
  for _ in range(50):net(x)
 torch.cuda.synchronize()
 names=list(cases())
 if a.core:names=['full']+[n for n in names if n.startswith('components_') or n.startswith('final')]
 if a.smoke:names=['full']
 if a.only_case:names=[a.only_case]
 names=names[a.shard::a.shards]
 warm_route={k:v for k,v in routes[0].items() if k!='gt_xy'};warm_route['gt_xy']=ForbiddenGroundTruth();warm_timer=Timer(net,a.mode,False,images);city=routes[0]['name'].split('/')[0]
 with torch.no_grad():rollout(m,vs[city],gs[city],warm_route,dict(cfg,temperature=s['temperatures'][city],_benchmark=warm_timer),'cuda',limit=12 if a.smoke else 50)
 torch.cuda.synchronize()
 report=dict(shard=a.shard,shards=a.shards,mode=a.mode,profile=a.profile,GPU=torch.cuda.get_device_name(),physical_GPU=os.getenv('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,CPU_threads=2,CPU_affinity=sorted(os.sched_getaffinity(0)),precision='FP32, TF32 off, cudnn benchmark on',preparation_s=time.time()-started,route_cache_preparation_s=time.time()-prep,network_warmup=50,full_pipeline_warmup=12 if a.smoke else 50,score_frames='all1482 including route start; no per-route warmup deletion',weights_SHA256=hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),gallery_cache='backbone576 and visual512 precomputed offline; fresh queryCNN once per frame',timer='synchronized CPU wall time; after initial route setup; ends after recurrent feedback and CPU final XY; diagnostic row construction/metrics/CSV excluded; setup separately recorded')
 save_json(D/'PROTOCOL.json',report);results={}
 for repeat in range(a.repeat):
  order=list(names);random.Random(1000+repeat).shuffle(order);save_json(D/('ORDER_%d.json'%repeat),order)
  for name in order:
   dest=D/('%s_r%d'%(name,repeat));dest.mkdir(exist_ok=True)
   if (dest/'metrics.json').exists():results[dest.name]=json.loads((dest/'metrics.json').read_text());continue
   conf=dict(cfg,**cases()[name]);m.frame_window=conf.get('frame_window',3);tm=Timer(net,a.mode,a.profile,images);rows=[];save_json(D/'STATUS.json',dict(case=name,repeat=repeat,state='running',completed=len(results),total=len(names)*a.repeat))
   for r in routes:
    c=r['name'].split('/')[0];inp={k:v for k,v in r.items() if k!='gt_xy'};inp['gt_xy']=ForbiddenGroundTruth();cc=dict(conf,temperature=s['temperatures'][c],_benchmark=tm)
    with torch.no_grad():result=rollout(m,vs[c],gs[c],inp,cc,'cuda',limit=12 if a.smoke else None)
    rows.extend(result['rows'])
   expected=12 if a.smoke else 1482;assert len(rows)==expected
   if a.mode!='features':assert tm.encodes==expected,tm.encodes
   record=dict(summary(rows),configuration=cases()[name],repeat=repeat,query_backbone_calls=tm.encodes,route_setup=tm.setups,first_frame_plus_setup_mean_ms=float(np.mean([next(q['IT_ms'] for q in rows if q['route']==r['route'])+r['setup_ms'] for r in tm.setups])))
   if a.profile:
    keys=set(rows[0])-{'route','frame_id','IT_ms','pred_x','pred_y'};record['stages_mean_ms']={k:float(np.mean([q.get(k,0.) for q in rows])) for k in sorted(keys)}
    stages=record['stages_mean_ms'];record['final_refine_mean_ms']=sum(stages.get(k,0.) for k in ['final_neighborhood','final_rescoring','second_MS_or_decoder']);record['pure_final_decoder_mean_ms']=stages.get('second_MS_or_decoder',0.)
   with (dest/'per_frame.csv').open('w') as f:
    fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
   save_json(dest/'metrics.json',record);results[dest.name]=record;save_json(D/'RESULTS.json',results);print(dest.name,json.dumps(record),flush=True)
 save_json(D/'FINISHED.json',dict(complete=True,variants=len(results),elapsed_s=time.time()-started))
if __name__=='__main__':main()
