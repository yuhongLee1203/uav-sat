from pathlib import Path
import sys,json,csv,math
import torch,numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;root=O.parent;label=sys.argv[1];D=root/label;out=O/label;out.mkdir(exist_ok=True);sys.path.insert(0,str(D))
from model import PaperMemory,VisualHeads,FrozenBackbone
from engine import Gallery,rollout
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35);dev=torch.device('cuda');s=torch.load(D/'SOURCE.pt',map_location='cpu');m=PaperMemory(s['cfg']['initial_speed']).to(dev);m.load_state_dict(s['memory']);m.eval();m.frame_window=3
backbone=FrozenBackbone().to(dev);backbone.network.load_state_dict(s['backbone']);backbone.eval();vs={};gs={};routes=torch.load(D/'data/test.pt',map_location='cpu')
for c in s['temperatures']:
 v=VisualHeads().to(dev);v.load_state_dict(s['visual'][c]);v.eval().requires_grad_(False);g=Gallery(c,dev);g.embed(v);vs[c]=v;gs[c]=g
class ForbiddenGT:
 def __getitem__(self,k):raise AssertionError('GT used by inference')
raw={r['name']:torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float()/255 for p in r['image_paths'][:64]]).to(dev) for r in routes}
cases={'full':{},'no_gru':dict(use_gru=False),'no_kalman':dict(use_kalman=False),'no_refine':dict(use_refine=False),'baseline':dict(use_gru=False,use_kalman=False,use_refine=False),'gru_only':dict(use_gru=True,use_kalman=False,use_refine=False),'kalman_only':dict(use_gru=False,use_kalman=True,use_refine=False),'refine_only':dict(use_gru=False,use_kalman=False,use_refine=True),**{'grid%d'%g:dict(final_grid=g) for g in [4,6,7,8]}}
allrows=[];results={}
for name,change in cases.items():
 rows=[]
 for r in routes:
  c=r['name'].split('/')[0];inp={k:v for k,v in r.items() if k!='gt_xy'};inp.update(gt_xy=ForbiddenGT(),_raw_images=raw[r['name']]);cfg=dict(s['cfg'],temperature=s['temperatures'][c],measure_time=True,_backbone=backbone,**change)
  with torch.no_grad():data=rollout(m,vs[c],gs[c],inp,cfg,dev,limit=64)['rows']
  for idx,q in enumerate(data):rows.append(dict(variant=name,route=q['route'],frame_id=q['frame_id'],warmup=idx<5,IT_ms=q['IT_ms'],final_IT_ms=q['final_IT_ms']))
 usable=[q for q in rows if not q['warmup']];assert len(usable)==472 and all(q['IT_ms']>0 for q in usable)
 results[name]=dict(IT_ms=float(np.mean([q['IT_ms'] for q in usable])),final_IT_ms=float(np.mean([q['final_IT_ms'] for q in usable])),timing_N=472,hardware='RTX3090',protocol='GPU image to backbone to XY; synchronized wall time; prebuilt satellite descriptors; first5 per route warmup',configuration=change)
 allrows.extend(rows);(out/'計時摘要.json').write_text(json.dumps(results,indent=2));print(name,results[name],flush=True)
with (out/'逐筆計時.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]),lineterminator='\n');w.writeheader();w.writerows(allrows)
(out/'FINISHED.json').write_text(json.dumps(dict(complete=True,variants=12,records=len(allrows),usable_per_variant=472)))
