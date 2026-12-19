"""完整模型續訓：保留連續optimizer，以固定最後epoch與Val最佳各自存檔。"""
from pathlib import Path
import argparse,json,random,time,hashlib
import numpy as np
import torch
from runtime import load_models,evaluate,metrics,save_json,state_dict
from engine import rollout
from data import audit_cached_splits

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true');p.add_argument('--frame-window',type=int,choices=[1,2,3],default=3);a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(2401);random.seed(2401);np.random.seed(2401)
 D=Path(a.output);D.mkdir(parents=True,exist_ok=True);data=Path(a.data_dir);save_json(D/'split_audit.json',audit_cached_splits(data))
 source,_,m,vs,gs=load_models(a.checkpoint,data,a.device)
 release=dict(model='v43_5p0905',manifest_SHA256=json.loads((Path(__file__).parent/'assets/dataset_summary.json').read_text())['manifest_SHA256'],reproduction_source_SHA256=source.get('release',{}).get('reproduction_source_SHA256',hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()))
 cfg=json.loads((Path(__file__).parent/'config.json').read_text());temps=cfg.get('temperatures',source['temperatures']);m.frame_window=a.frame_window
 train=torch.load(data/'train.pt',map_location='cpu');val=torch.load(data/'val.pt',map_location='cpu');history=[]
 groups=[dict(params=getattr(m,n).parameters(),lr=cfg['variance_lr'] if n=='variance' else cfg['temporal_lr']) for n in ['projectors','gru','correction','variance','motion','heading']]
 for v in vs.values():
  v.requires_grad_(bool(cfg.get('joint_visual_training',True)))
  if cfg.get('joint_visual_training',True):groups.append(dict(params=v.parameters(),lr=cfg['joint_visual_lr']))
 optimizer=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay']);cfg['joint_visual_training']=bool(cfg.get('joint_visual_training',True))
 def validate():
  rows=evaluate(m,vs,gs,val[:1] if a.smoke else val,cfg,temps,a.device,limit=12 if a.smoke else None);return metrics(rows)
 def payload(epoch,result):
  return dict(release=release,backbone=source['backbone'],backbone_feature_contract=source.get('backbone_feature_contract',{}),memory=state_dict(m),visual={c:state_dict(v) for c,v in vs.items()},cfg=cfg,temperatures=temps,epoch=epoch,frame_window=a.frame_window,Val_MLE_m=result['MLE_m'],history=history,Train_Test_overlap_N=0)
 result=validate();best=result['MLE_m'];torch.save(payload(0,result),D/'best.pt');started=time.time()
 for epoch in range(1,2 if a.smoke else cfg['temporal_epochs']+1):
  bycity={c:[r for r in train if r['name'].split('/')[0]==c] for c in temps};cities=list(temps);shift=(epoch-1)%len(cities);cities=cities[shift:]+cities[:shift];order=[]
  while any(bycity.values()):
   for c in cities:
    if bycity[c]:order.append(bycity[c].pop(0))
  save_json(D/('train_order_epoch_%02d.json'%epoch),[r['name'] for r in order]);losses=[]
  for i,r in enumerate(order[:1] if a.smoke else order):
   city=r['name'].split('/')[0];z=rollout(m,vs[city],gs[city],r,dict(cfg,temperature=temps[city]),a.device,optimizer,limit=36 if a.smoke else None);losses.append(z['loss'])
   save_json(D/'status.json',dict(epoch=epoch,route=i+1,total_routes=len(order),seconds=time.time()-started))
  for c in temps:gs[c].embed(vs[c])
  result=validate();history.append(dict(epoch=epoch,loss=float(np.mean(losses)),Val=result));current=payload(epoch,result);torch.save(current,D/'latest.pt');torch.save(dict(current,optimizer=optimizer.state_dict()),D/'resume.pt')
  if result['MLE_m']<best:best=result['MLE_m'];torch.save(current,D/'best.pt')
  save_json(D/'history.json',history);print(history[-1],flush=True)
 save_json(D/'finished.json',dict(complete=True,smoke=a.smoke,seconds=time.time()-started,release_checkpoint='latest.pt',best_Val_MLE_m=best))
if __name__=='__main__':main()
