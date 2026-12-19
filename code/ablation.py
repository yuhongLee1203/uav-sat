"""同一權重、完整路徑的推論消融；預測後才讀取評分座標。"""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from runtime import load_models,metrics,save_json,ForbiddenGroundTruth
from engine import rollout
from model import FrozenBackbone

def cases():
 out={'full':{}}
 for g,k,f in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(0,1,1),(1,0,1),(1,1,0)]:out['components_%d%d%d'%(g,k,f)]=dict(use_gru=bool(g),use_kalman=bool(k),use_refine=bool(f))
 for n in [1,2]:out['frames%d'%n]={'frame_window':n}
 for n in [1,8,32]:out['reset%d'%n]={'hidden_reset_interval':n}
 for n in [4,5,7,8]:out['initial%d'%n]={'initial_grid':n}
 for n in [4,6,7,8]:out['final%d'%n]={'final_grid':n}
 for c in ['visual_anchor','blend']:out['center_'+c]={'final_search_center':c}
 for n in [1,2,4,5,10]:out['iterations%d'%n]={'final_ms_iterations':n}
 for n in [.5,.8,1.4]:out['bandwidth'+str(n)]={'final_bandwidth':n}
 for c in ['argmax','weighted_average']:out['decoder_'+c]={'final_decoder':c}
 for n in [.1,.5,.9]:out['gain'+str(n)]={'fixed_position_gain':n}
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--case',choices=list(cases())+['all'],default='all');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda');p.add_argument('--timing',action='store_true');a=p.parse_args()
 if a.timing:p.error('IT請使用benchmark.py；ablation.py只負責精度消融，避免沿用舊的GPUtensor計時範圍。')
 torch.set_num_threads(1);d=Path(a.output);d.mkdir(parents=True,exist_ok=True);s,cfg,m,vs,gs=load_models(a.checkpoint,a.data_dir,a.device);routes=torch.load(Path(a.data_dir)/'test.pt',map_location='cpu');backbone=None
 if a.timing:backbone=FrozenBackbone().to(a.device);backbone.network.load_state_dict(s['backbone']);backbone.eval()
 selected=list(cases().items()) if a.case=='all' else [(a.case,cases()[a.case])];selected=selected[a.shard::a.shards]
 for name,change in selected:
  dest=d/name
  if (dest/'metrics.json').exists():continue
  dest.mkdir(exist_ok=True);conf=dict(cfg,**change);m.frame_window=conf.get('frame_window',3);rows=[];timed=[];started=time.time()
  save_json(d/('status_%d.json'%a.shard),dict(case=name,status='running'))
  for route in routes:
   city=route['name'].split('/')[0];r={k:v for k,v in route.items() if k!='gt_xy'};r['gt_xy']=ForbiddenGroundTruth();cc=dict(conf,temperature=s['temperatures'][city])
   with torch.no_grad():result=rollout(m,vs[city],gs[city],r,cc,a.device,limit=a.limit)
   for i,q in enumerate(result['rows']):
    gt=route['gt_xy'][i];q.update(gt_x=float(gt[0]),gt_y=float(gt[1]),error_m=float(np.hypot(q['pred_x']-float(gt[0]),q['pred_y']-float(gt[1]))))
   rows.extend(result['rows'])
   if a.timing:
    from PIL import Image
    raw=torch.stack([torch.from_numpy(np.asarray(Image.open(x).convert('RGB')).copy()).permute(2,0,1).float()/255 for x in route['image_paths'][:64]]).to(a.device)
    r=dict(r,features=route['features'].clone(),_raw_images=raw);cc.update(measure_time=True,_backbone=backbone)
    with torch.no_grad():tt=rollout(m,vs[city],gs[city],r,cc,a.device,limit=min(64,a.limit) if a.limit else 64)['rows']
    timed.extend(tt[5:])
  expected=sum(min(len(r['gt_xy']),a.limit) if a.limit else len(r['gt_xy']) for r in routes);assert len(rows)==expected
  metric=dict(metrics(rows),settings=change,seconds=time.time()-started,current_GT_input=False,checkpoint=str(a.checkpoint))
  if timed:metric.update(IT_ms=float(np.mean([q['IT_ms'] for q in timed])),final_IT_ms=float(np.mean([q['final_IT_ms'] for q in timed])),timing_N=len(timed));save_json(dest/'timing.json',timed)
  with (dest/'per_frame.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
  save_json(dest/'metrics.json',metric);print(name,json.dumps(metric),flush=True)
 save_json(d/('finished_%d.json'%a.shard),dict(complete=True,cases=[x[0] for x in selected]))
if __name__=='__main__':main()
