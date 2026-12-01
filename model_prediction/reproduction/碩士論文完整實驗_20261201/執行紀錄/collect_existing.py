from pathlib import Path
import json,csv,math
import numpy as np
O=Path(__file__).resolve().parent;R=Path('/yh/study/uav-sat');D=O/'shared';D.mkdir(exist_ok=True)
rows=[q for q in csv.DictReader((R/'evaluation_reproduction_20261201/PER_FRAME.csv').open()) if q['model']=='v39_DirectFinalMS'];e=np.array([math.hypot(float(q['pred_x'])-float(q['gt_x']),float(q['pred_y'])-float(q['gt_y'])) for q in rows]);assert len(e)==3534
result=dict(N=len(e),MLE_m=float(e.mean()),P90_m=float(np.percentile(e,90)),LSR10_pct=float(100*(e<=10).mean()),LSR15_pct=float(100*(e<=15).mean()),training='Train A; Test B+C',reference='逐幀GT衍生參考與歷史運動限制',paper_table11=dict(MLE_m=3.95,P90_m=7.46,LSR10_pct=98.36,LSR15_pct=99.52),paper_record='原PDF數值；未找到對應原始逐幀紀錄，與此TrainA/TestBC權重不混稱同一實驗')
(D/'嘉義_既有權重重測.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with (D/'嘉義_逐幀預測.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('Verified Chiayi:',result)
