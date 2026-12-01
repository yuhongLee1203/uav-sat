from pathlib import Path
import json,csv,math,re,hashlib
import numpy as np
O=Path(__file__).resolve().parent;root=O.parent;old=root.parent/'paper_tables_20261201';checks=[]
def verify(file,metric,N=1482):
 rows=list(csv.DictReader(file.open()));assert len(rows)==N,(file,len(rows));assert len({(q['route'],q['frame_id']) for q in rows})==N
 e=np.array([math.hypot(float(q['pred_x'])-float(q['gt_x']),float(q['pred_y'])-float(q['gt_y'])) for q in rows]);assert np.isfinite(e).all()
 r=dict(MLE_m=float(e.mean()),LSR3_pct=float(100*(e<=3).mean()),LSR15_pct=float(100*(e<=15).mean()))
 assert max(abs(r[k]-metric[k]) for k in r)<1e-8,(file,r,metric)
 checks.append(dict(file=str(file),N=N,verified=True,SHA256=hashlib.sha256(file.read_bytes()).hexdigest(),**r));return rows
for label in ['clean','test_trained']:
 source=json.loads((root/label/'RESULTS.json').read_text());prior=json.loads((old/label/'inference/RESULTS.json').read_text())
 for variant,r in source.items():verify(root/label/(variant+'_per_frame.csv'),r)
 for variant,r in prior.items():verify(old/label/'inference'/(variant+'_per_frame.csv'),r)
 for n in [1,2]:verify(old/label/('frames%d'%n)/'per_frame.csv',json.loads((old/label/('frames%d'%n)/'RESULT.json').read_text()))
 stages=json.loads((old/label/'inference/STAGES.json').read_text());rows=list(csv.DictReader((old/label/'inference/full_per_frame.csv').open()))
 for name,x,y in [('First Mean Shift','first_ms_x','first_ms_y'),('GRU-corrected measurement','measurement_x','measurement_y'),('Kalman posterior','kalman_x','kalman_y'),('Second Mean Shift','pred_x','pred_y')]:
  e=np.array([math.hypot(float(q[x])-float(q['gt_x']),float(q[y])-float(q['gt_y'])) for q in rows]);assert abs(e.mean()-stages[name]['MLE_m'])<1e-8
 regression=list(csv.DictReader((root/label/'initial6_regression_per_frame.csv').open()));assert all(a['route']==b['route'] and a['frame_id']==b['frame_id'] and max(abs(float(a[k])-float(b[k])) for k in ['pred_x','pred_y'])<1e-9 for a,b in zip(rows,regression))
 # Original model checkpoint must still be identical to the recorded source.
 source_sha=json.loads((root/'SOURCE.json').read_text())['weights'][label];assert hashlib.sha256((root/label/'SOURCE.pt').read_bytes()).hexdigest()==source_sha
 f=O/label/'FINISHED.json';assert json.loads(f.read_text())['complete']
 timed=list(csv.DictReader((O/label/'逐筆計時.csv').open()));timemetrics=json.loads((O/label/'計時摘要.json').read_text())
 for name,r in timemetrics.items():
  usable=[q for q in timed if q['variant']==name and q['warmup']=='False'];assert len(usable)==472
  for col in ['IT_ms','final_IT_ms']:
   assert abs(np.mean([float(q[col]) for q in usable])-r[col])<1e-10
  assert all(float(q['IT_ms'])>0 and 0<=float(q['final_IT_ms'])<=float(q['IT_ms']) for q in usable)
  checks.append(dict(weight=label,variant=name,timing_verified=True,N=472,IT_ms=r['IT_ms'],final_IT_ms=r['final_IT_ms']))
exact=[q for q in json.loads((O/'嘉義_全部原始軌跡紀錄.json').read_text()) if q.get('all_four_round_to_paper')];combined=[q for q in json.loads((O/'嘉義_同次實驗完整路徑彙總.json').read_text()) if q.get('all_four_round_to_paper')]
result=dict(complete=True,accuracy_csvs_verified=sum('file' in q for q in checks),timing_variants_verified=sum('timing_verified' in q for q in checks),current_sources_unchanged=True,initial6_pointwise_regression=True,checks=checks,original_Chiayi_Table11_reproduced=bool(exact or combined),Chiayi_exact_matches=exact+combined)
(O/'核對結果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print({k:v for k,v in result.items() if k!='checks'})
