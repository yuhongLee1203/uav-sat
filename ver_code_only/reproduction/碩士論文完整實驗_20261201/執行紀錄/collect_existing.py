from pathlib import Path
import json,csv,hashlib,math
import numpy as np
from pyproj import Transformer,Geod
O=Path(__file__).resolve().parent;R=O.parent.parent;D=O/'shared';D.mkdir(exist_ok=True)
meta=json.loads((R/'v41_multicam/results/KOSIM_REQUESTED_100_300_600_MLE_20261112.json').read_text());records=[];frames=[];base=R/'v41_multicam/altitude_checkpoint_frozen_20261109';geod=Geod(ellps='WGS84')
for item in meta['sources']:
 p=Path(item['result']);case=p.parent;h=item['height_m'];r=json.loads(p.read_text());source=case/'predictions.csv'
 rows=[q for q in csv.DictReader(source.open()) if q.get('split')=='test'];assert len(rows)=={100:1134,300:1235,600:1188}[h],(p,len(rows))
 project=base/'projects'/('%dm'%h);geo=json.loads((project/'data/geometry.json').read_text());queries=json.loads((project/'data/route_split/queries.json').read_text());lookup={q['id']:q for q in queries};assert len({q['group_id'] for q in rows})==len(rows)
 tf=Transformer.from_crs(3857,4326,always_xy=True);px=np.array([float(q['pred_x']) for q in rows]);py=np.array([float(q['pred_y']) for q in rows]);lon,lat=tf.transform(geo['origin_x_m']+px/geo['local_ground_scale'],geo['origin_y_m']-py/geo['local_ground_scale']);glon=np.array([lookup[q['group_id']]['longitude'] for q in rows]);glat=np.array([lookup[q['group_id']]['latitude'] for q in rows]);_,_,e=geod.inv(glon,glat,lon,lat)
 assert abs(float(e.mean())-item['MLE_m'])<1e-8,(item,float(e.mean()))
 for i,q in enumerate(rows):frames.append(dict(camera=item['camera'],height_m=h,frame_id=q['group_id'],pred_longitude=lon[i],pred_latitude=lat[i],gt_longitude=glon[i],gt_latitude=glat[i],error_m=e[i]))
 rec=dict(item,N=len(rows),MLE_m=float(e.mean()),source_SHA256=hashlib.sha256(p.read_bytes()).hexdigest(),predictions_SHA256=hashlib.sha256(source.read_bytes()).hexdigest(),inference_recipe=r);records.append(rec)
(D/'KoSim_各高度相機結果.json').write_text(json.dumps(dict(scope=meta['scope'],results=records,validation='WGS84 geodesic errors independently recomputed from saved coordinates; existing inference reused; no retraining'),ensure_ascii=False,indent=2))
with (D/'KoSim_逐幀預測.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(frames[0]),lineterminator='\n');w.writeheader();w.writerows(frames)
rows=[q for q in csv.DictReader((R/'evaluation_reproduction_20261201/PER_FRAME.csv').open()) if q['model']=='v39_DirectFinalMS'];e=np.array([math.hypot(float(q['pred_x'])-float(q['gt_x']),float(q['pred_y'])-float(q['gt_y'])) for q in rows]);assert len(e)==3534
result=dict(N=len(e),MLE_m=float(e.mean()),P90_m=float(np.percentile(e,90)),LSR10_pct=float(100*(e<=10).mean()),LSR15_pct=float(100*(e<=15).mean()),training='Train A; Test B+C',reference='逐幀GT衍生參考與歷史運動限制',paper_table11=dict(MLE_m=3.95,P90_m=7.46,LSR10_pct=98.36,LSR15_pct=99.52),paper_record='原PDF數值；未找到對應原始逐幀紀錄，與此TrainA/TestBC權重不混稱同一實驗')
(D/'嘉義_既有權重重測.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with (D/'嘉義_逐幀預測.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('Verified KoSim 12 cases,',len(frames),'frames; Chiayi',result)
