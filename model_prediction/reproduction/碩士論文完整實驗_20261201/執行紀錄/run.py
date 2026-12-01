from pathlib import Path
import sys,json,csv,time
import torch,numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;label=sys.argv[1];D=O/label;sys.path.insert(0,str(D))
from engine import Gallery,rollout
from model import PaperMemory,VisualHeads,FrozenBackbone
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35);dev=torch.device('cuda');s=torch.load(D/'SOURCE.pt',map_location='cpu');m=PaperMemory(s['cfg']['initial_speed']).to(dev);m.load_state_dict(s['memory']);m.eval();m.frame_window=3
backbone=FrozenBackbone().to(dev);backbone.network.load_state_dict(s['backbone']);backbone.eval();vs={};gs={};routes=torch.load(D/'data/test.pt',map_location='cpu')
for c in s['temperatures']:
 v=VisualHeads().to(dev);v.load_state_dict(s['visual'][c]);v.eval().requires_grad_(False);g=Gallery(c,dev);g.embed(v);vs[c]=v;gs[c]=g
class ForbiddenGT:
 def __getitem__(self,k):raise AssertionError('GT reached inference')
raw={r['name']:torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float()/255 for p in r['image_paths'][:64]]).to(dev) for r in routes}
def run(r,cfg,timing=False):
 c=r['name'].split('/')[0];g=gs[c];g.initial_grid=cfg.get('initial_grid',6);inp={k:v for k,v in r.items() if k!='gt_xy'};inp['gt_xy']=ForbiddenGT();cfg=dict(cfg,temperature=s['temperatures'][c])
 if timing:inp['_raw_images']=raw[r['name']];cfg.update(measure_time=True,_backbone=backbone)
 with torch.no_grad():rows=rollout(m,vs[c],g,inp,cfg,dev,limit=64 if timing else None)['rows']
 for i,q in enumerate(rows):
  q['gt_x'],q['gt_y']=map(float,r['gt_xy'][i]);q['error_m']=float(np.hypot(q['pred_x']-q['gt_x'],q['pred_y']-q['gt_y']))
 return rows
cases={'baseline':dict(use_gru=False,use_kalman=False,use_refine=False),'gru_only':dict(use_gru=True,use_kalman=False,use_refine=False),'kalman_only':dict(use_gru=False,use_kalman=True,use_refine=False),'refine_only':dict(use_gru=False,use_kalman=False,use_refine=True),**{'reset%d'%n:dict(hidden_reset_interval=n) for n in [1,8,32]},**{'initial%d'%n:dict(initial_grid=n) for n in [4,5,7,8]},'initial6_regression':dict(initial_grid=6)}
if '--smoke' in sys.argv:cases={'initial6_regression':dict(initial_grid=6)}
res={}
for name,change in cases.items():
 cfg=dict(s['cfg'],**change);rows=[];t=time.time()
 (D/'STATUS.json').write_text(json.dumps(dict(case=name,state='running')))
 for r in routes:rows.extend(run(r,cfg))
 assert len(rows)==1482 and len({(q['route'],q['frame_id']) for q in rows})==1482
 e=np.array([q['error_m'] for q in rows]);metric=dict(N=len(e),MLE_m=float(e.mean()),LSR3_pct=float(100*(e<=3).mean()),LSR15_pct=float(100*(e<=15).mean()),settings=change,inference_current_GT=False)
 if name=='initial6_regression':
  old=json.loads((O.parent/'paper_tables_20261201'/label/'inference/RESULTS.json').read_text())['full'];assert abs(metric['MLE_m']-old['MLE_m'])<1e-9
 if name in ['baseline','gru_only','kalman_only','refine_only']:
  timed=[]
  for r in routes:timed.extend(run(r,cfg,True)[5:])
  metric.update(IT_ms=float(np.mean([q['IT_ms'] for q in timed])),timing_N=len(timed))
 with (D/(name+'_per_frame.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 res[name]=metric;(D/'RESULTS.json').write_text(json.dumps(res,indent=2));print(name,metric,'seconds',time.time()-t,flush=True)
(D/('SMOKE_FINISHED.json' if '--smoke' in sys.argv else 'FINISHED.json')).write_text(json.dumps(dict(complete=True,N=1482,cases=list(res))))
