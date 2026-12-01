from pathlib import Path
import sys,json,time,hashlib,csv,copy
import torch,numpy as np
from PIL import Image
O=Path(sys.argv[1]).resolve();sys.path.insert(0,str(O));from model import PaperMemory,VisualHeads,FrozenBackbone
from engine import Gallery,rollout
D=O/'inference';D.mkdir(exist_ok=True);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35);dev=torch.device('cuda');s=torch.load(O/'SOURCE.pt',map_location='cpu');m=PaperMemory(s['cfg']['initial_speed']).to(dev);m.load_state_dict(s['memory']);m.eval();vs={};gs={};routes=torch.load(O/'data/test.pt',map_location='cpu');backbone=FrozenBackbone().to(dev);backbone.network.load_state_dict(s['backbone']);backbone.eval();base=dict(s['cfg']);m.frame_window=3
class ForbiddenGT:
 def __getitem__(self,k):raise AssertionError('Current/future GT reached inference')
def run(route,cfg,timing=False):
 c=route['name'].split('/')[0];inp={k:v for k,v in route.items() if k!='gt_xy'};inp['gt_xy']=ForbiddenGT()
 if timing:inp['_raw_images']=raw[route['name']];cfg=dict(cfg,measure_time=True,_backbone=backbone)
 with torch.no_grad():x=rollout(m,vs[c],gs[c],inp,dict(cfg,temperature=s['temperatures'][c]),dev,limit=64 if timing else None)
 for i,q in enumerate(x['rows']):
  gt=route['gt_xy'][i];q['gt_x']=float(gt[0]);q['gt_y']=float(gt[1]);q['error_m']=float(np.hypot(q['pred_x']-q['gt_x'],q['pred_y']-q['gt_y']))
 return x['rows']
for c in s['temperatures']:
 v=VisualHeads().to(dev);v.load_state_dict(s['visual'][c]);v.eval().requires_grad_(False);g=Gallery(c,dev);g.embed(v);vs[c]=v;gs[c]=g
raw={}
for r in routes:
 ims=[torch.from_numpy(np.asarray(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float()/255 for p in r['image_paths'][:64]];raw[r['name']]=torch.stack(ims).to(dev)
# Confirm fresh backbone input matches the cached feature contract numerically.
with torch.no_grad():
 r=routes[0];difference=float((backbone(raw[r['name']][:1])-r['features'][:1].to(dev).float()).abs().max())
(D/'BACKBONE_CHECK.json').write_text(json.dumps(dict(max_abs_feature_difference=difference,timing_only_raw_input=True)))
variants={'full':{},'no_gru':dict(use_gru=False),'no_kalman':dict(use_kalman=False),'no_refine':dict(use_refine=False),'center_visual':dict(final_center='visual'),'center_blend':dict(final_center='blend'),**{'grid%d'%g:dict(final_grid=g) for g in [4,6,7,8]}}
if '--centers' in sys.argv:variants={k:v for k,v in variants.items() if k.startswith('center_')}
results=json.loads((D/'RESULTS.json').read_text()) if '--centers' in sys.argv else {}
for name,change in variants.items():
 (D/'STATUS.json').write_text(json.dumps(dict(phase='accuracy',variant=name,total=len(variants))));cfg=dict(base,**change);allrows=[]
 for r in routes:allrows.extend(run(r,cfg))
 assert len(allrows)==1482
 e=np.array([q['error_m'] for q in allrows]);metric=dict(N=len(e),MLE_m=float(e.mean()),LSR3_pct=float(100*(e<=3).mean()),LSR15_pct=float(100*(e<=15).mean()))
 if name=='full':
  reference=6.283674329355248 if O.name=='clean' else 3.1892776448933624
  assert abs(metric['MLE_m']-reference)<1e-9,(metric,reference)
  stages={}
  for label,x,y in [('First Mean Shift','first_ms_x','first_ms_y'),('GRU-corrected measurement','measurement_x','measurement_y'),('Kalman posterior','kalman_x','kalman_y'),('Second Mean Shift','pred_x','pred_y')]:
   err=np.array([np.hypot(q[x]-q['gt_x'],q[y]-q['gt_y']) for q in allrows]);stages[label]=dict(MLE_m=float(err.mean()),LSR3_pct=float(100*(err<=3).mean()),LSR15_pct=float(100*(err<=15).mean()))
  (D/'STAGES.json').write_text(json.dumps(stages,indent=2))
 with (D/(name+'_per_frame.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 # Timings use raw GPU image inputs and separate rollouts, leaving accuracy untouched.
 (D/'STATUS.json').write_text(json.dumps(dict(phase='timing',variant=name)));timed=[]
 if '--centers' in sys.argv:
  metric.update({k:results[name][k] for k in ['IT_ms','final_IT_ms','timing_N']});metric['MS_seed']='Kalman posterior fixed';results[name]=metric;(D/'RESULTS.json').write_text(json.dumps(results,indent=2));print(name,metric,flush=True);continue
 for r in routes:timed.extend(run(r,cfg,True)[5:])
 metric.update(IT_ms=float(np.mean([q['IT_ms'] for q in timed])),final_IT_ms=float(np.mean([q['final_IT_ms'] for q in timed])),timing_N=len(timed))
 results[name]=metric;(D/'RESULTS.json').write_text(json.dumps(results,indent=2));print(name,metric,flush=True)
(D/'FINISHED.json').write_text(json.dumps(dict(complete=True,checkpoint_SHA256=hashlib.sha256((O/'SOURCE.pt').read_bytes()).hexdigest(),inference_current_GT=False,Test_training_N=0 if O.name=='clean' else 1482)))
