from pathlib import Path
import os,sys,json,torch,numpy as np,csv,hashlib,time
R=Path('/yh/study/uav-sat');O=Path(__file__).resolve().parent;torch.set_num_threads(1);dev=torch.device('cuda')
for name,checkpoint,engine,data in [
 ('v43_clean',R/'v43/experiments/clean_restart_20261130/SOURCE.pt',R/'v43/experiments/clean_restart_20261130',R/'v43/experiments/clean_restart_20261130/data'),
 ('v43_test_trained',R/'vAll_weight/v43_90K_MLE_3p1893/model.pt',R/'v43/experiments/last_seven_tail_repair_20261129',R/'v43/experiments/last_seven_tail_repair_20261129/data')]:
 sys.path.insert(0,str(engine))
 for mod in ['model','engine']:sys.modules.pop(mod,None)
 from model import PaperMemory,VisualHeads
 from engine import Gallery,rollout
 begin=time.time();s=torch.load(checkpoint,map_location='cpu');m=PaperMemory(s['cfg']['initial_speed']).to(dev);m.load_state_dict(s['memory']);m.eval();routes=torch.load(data/'test.pt',map_location='cpu');rows=[]
 for city in s['temperatures']:
  v=VisualHeads().to(dev);v.load_state_dict(s['visual'][city]);v.eval().requires_grad_(False);g=Gallery(city,dev);g.embed(v)
  for r in routes:
   if not r['name'].startswith(city+'/'):continue
   with torch.no_grad():x=rollout(m,v,g,{k:v for k,v in r.items() if k!='gt_xy'},dict(s['cfg'],temperature=s['temperatures'][city]),dev)
   for i,q in enumerate(x['rows']):
    gt=r['gt_xy'][i];q.update(gt_x=float(gt[0]),gt_y=float(gt[1]));q['error_m']=float(np.hypot(q['pred_x']-q['gt_x'],q['pred_y']-q['gt_y']));rows.append(q)
   print(name,r['name'],len(x['rows']),flush=True)
  del v,g
 e=np.array([r['error_m'] for r in rows]);assert len(e)==1482
 with (O/(name+'_per_frame.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(N=len(e),MLE_m=float(e.mean()),LSR3_pct=float(100*(e<=3).mean()),LSR15_pct=float(100*(e<=15).mean()),checkpoint=str(checkpoint),SHA256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),inference_current_GT=False,Test_training_N=0 if name=='v43_clean' else 1482,engine=str(engine),data=str(data),elapsed_s=time.time()-begin)
 (O/(name+'.json')).write_text(json.dumps(result,indent=2));print(result,flush=True)
 del m;sys.path.remove(str(engine));torch.cuda.empty_cache()
