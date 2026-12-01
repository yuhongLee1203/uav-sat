from pathlib import Path
import json,csv,math,time
import numpy as np
R=Path('/yh/study/uav-sat/v39_DirectFinalMS');O=Path(__file__).resolve().parent;found=[]
for p in R.rglob('*.json'):
 try:d=json.loads(p.read_text())
 except Exception:continue
 def scan(v,path=''):
  if isinstance(v,dict):
   for k,x in v.items():
    if isinstance(x,(int,float)) and ('mle' in k.lower() or 'meanle' in k.lower()) and 3.8<float(x)<4.1:found.append(dict(file=str(p),key=path+'/'+k,value=x))
    if isinstance(x,(dict,list)):scan(x,path+'/'+k)
  elif isinstance(v,list):
   for i,x in enumerate(v):scan(x,path+'/'+str(i))
 scan(d)
(O/'嘉義_鄰近原論文MLE紀錄.json').write_text(json.dumps(found,ensure_ascii=False,indent=2));print(json.dumps(found,ensure_ascii=False,indent=2),flush=True)
results=[];groups={}
for p in sorted(R.rglob('*frames.csv')):
 try:
  with p.open() as f:
   rd=csv.DictReader(f);fields=set(rd.fieldnames or [])
   keys=next((a for a in [('final_x','final_y','gt_x','gt_y'),('pred_x','pred_y','gt_x','gt_y'),('predicted_x','predicted_y','gt_x','gt_y')] if set(a)<=fields),None)
   if not keys:continue
   e=[]
   for row in rd:
    z=[float(row[k]) for k in keys];err=math.hypot(z[0]-z[2],z[1]-z[3]);
    if math.isfinite(err):e.append(err)
  if not e:continue
  e=np.array(e);groups.setdefault(str(p.parent),[]).append(e);m=dict(file=str(p),N=len(e),MLE_m=float(e.mean()),P90_m=float(np.percentile(e,90)),LSR10_pct=float(100*(e<=10).mean()),LSR15_pct=float(100*(e<=15).mean()));m['all_four_round_to_paper']=all(round(m[k],2)==v for k,v in [('MLE_m',3.95),('P90_m',7.46),('LSR10_pct',98.36),('LSR15_pct',99.52)]);results.append(m)
 except Exception as ex:results.append(dict(file=str(p),error=str(ex)))
(O/'嘉義_全部原始軌跡紀錄.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));near=sorted([q for q in results if 'MLE_m' in q],key=lambda q:abs(q['MLE_m']-3.95))[:12];print('CSV_COUNT',len(results),'EXACT',[q for q in results if q.get('all_four_round_to_paper')],'NEAREST',near,flush=True)

combined=[]
for folder,parts in groups.items():
 if len(parts)<2:continue
 e=np.concatenate(parts);m=dict(folder=folder,files=len(parts),N=len(e),MLE_m=float(e.mean()),P90_m=float(np.percentile(e,90)),LSR10_pct=float(100*(e<=10).mean()),LSR15_pct=float(100*(e<=15).mean()));m['all_four_round_to_paper']=all(round(m[k],2)==v for k,v in [('MLE_m',3.95),('P90_m',7.46),('LSR10_pct',98.36),('LSR15_pct',99.52)]);combined.append(m)
(O/'嘉義_同次實驗完整路徑彙總.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2));print('COMBINED_EXACT',[q for q in combined if q['all_four_round_to_paper']],flush=True)
