from pathlib import Path
import re,json,csv,math
import numpy as np
O=Path(__file__).resolve().parent;old=O.parent/'paper_tables_20261201'
names={'clean':'訓練測試分開_完整實驗表格.md','test_trained':'測試資料參與訓練_完整實驗表格.md'}
def read(p):return json.loads(p.read_text())
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
def metrics(r,it=False):return [f'{r[k]:.2f}' for k in ['LSR3_pct','LSR15_pct','MLE_m']]+([f"{r['IT_ms']:.2f}"] if it else [])
def refresh():
 shared=O/'shared';kosim=read(shared/'KoSim_各高度相機結果.json');chi=read(shared/'嘉義_既有權重重測.json')
 for label,filename in names.items():
  d=O/label;new=read(d/'RESULTS.json');original=read(old/label/'inference/RESULTS.json');full=original['full']
  for variant,r in new.items():
   rows=list(csv.DictReader((d/(variant+'_per_frame.csv')).open()));e=np.array([math.hypot(float(q['pred_x'])-float(q['gt_x']),float(q['pred_y'])-float(q['gt_y'])) for q in rows]);assert len(rows)==1482 and abs(e.mean()-r['MLE_m'])<1e-9
  sections=re.split(r'\n## Table \d+[^\n]*\n',(old/(label+'_tables.md')).read_text())[1:];assert len(sections)==6
  # Old final section also contains measurement definitions; preserve them with table9.
  title='訓練測試分開（6.28m權重）' if label=='clean' else '測試資料參與訓練（3.19m權重）'
  intro=['# 碩士論文完整實驗表格：'+title,'','[回到操作手冊](../../README.md) · [另一份權重與結果索引](README.md)','','本檔按碩士論文12張表的順序整理。90K使用此份權重，完整8條路徑共1,482筆；數字保留兩位小數，原始CSV保留完整精度。','',('此份權重的Test沒有加入訓練。' if label=='clean' else '此份權重曾使用全部1,482筆Test訓練；這些是參與訓練資料的評估結果。'),'兩份權重推論時均使用已知起點及靜態waypoint，不輸入逐幀GT座標。嘉義及KoSim各自使用原有資料集模型，放在Table11、12，並非將此90K權重套用到其他資料集。','']
  titles={1:'主定位結果',2:'雙模組與完整模型消融',3:'單一模組消融',4:'各定位階段精度',5:'最終衛星搜尋中心',6:'輸入影格視窗',7:'GRU狀態重置間隔',8:'第一次候選lattice',9:'第二次候選lattice',10:'八條測試路徑',11:'嘉義重複紋理場景',12:'KoSim多相機與高度'}
  intro+=['- [Table %d：%s](#table-%d)'%(i,titles[i],i) for i in range(1,13)];lines=intro
  def add(i,body):lines.extend(['',f'<a id="table-{i}"></a>',f'## Table {i}　{titles[i]}','',body.strip()])
  for i,oldindex in [(1,0),(2,1)]:add(i,sections[oldindex])
  add(3,table(['GRU','Kalman','Final refine','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓','IT (ms) ↓'],[[g,k,f]+metrics(new[n],True) for n,g,k,f in [('baseline','×','×','×'),('gru_only','✓','×','×'),('kalman_only','×','✓','×'),('refine_only','×','×','✓')]])+'\n\n同一來源權重的推論消融，不重新訓練。關閉GRU時，相關heads一併停用，使用固定初始運動、零轉向及正量測變異數；關閉Kalman時採量測位置；關閉refinement時直接輸出前段位置。每組重新初始化、完整跑完路徑，搜尋回饋也依該組輸出持續傳遞。IT沿用Table2的輸入與同步計時範圍，但為本輪獨立量測，不能視為可精確相加的固定模組成本。')
  for i,oldindex in [(4,2),(5,3),(6,4)]:add(i,sections[oldindex])
  add(7,table(['GRU狀態重置','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],[[title]+metrics(r) for title,r in [('每個觀測',new['reset1']),('每8個觀測',new['reset8']),('每32個觀測',new['reset32']),('整條路徑保留',full)]])+'\n\n僅將GRU hidden state設回初始狀態；3幀輸入、previous information、Kalman狀態與最終位置回饋均保留。每條路徑開始時，所有時序狀態正常初始化。')
  add(8,table(['第一次lattice','前向候選數','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],[[f'{g}×{g}',g*g//2]+metrics(full if g==6 else new['initial%d'%g]) for g in [4,5,6,7,8]])+'\n\n第二次固定5×5，其他權重、stride與解碼參數不變。以航向投影排序保留floor(n²/2)個前向候選；6×6回歸檢查與原始完整模型逐項相符。')
  add(9,sections[5].replace('Table6只計','Table9只計'))
  rows=list(csv.DictReader((old/label/'inference/full_per_frame.csv').open()));groups={}
  for q in rows:groups.setdefault(q['route'],[]).append(q)
  route_rows=[]
  for route,group in sorted(groups.items()):
   e=np.array([float(q['error_m']) for q in group]);route_rows.append([route,len(e),f'{100*(e<=3).mean():.2f}',f'{100*(e<=15).mean():.2f}',f'{e.mean():.2f}'])
  route_rows.append(['全部',1482]+metrics(full));add(10,table(['城市／路徑','N','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],route_rows)+'\n\n由同一完整模型逐幀結果重算；全部列按1,482個觀測加權，不先平均路徑。')
  add(11,table(['來源','N','MLE (m) ↓','P90 (m) ↓','LSR@10 (%) ↑','LSR@15 (%) ↑'],[['碩士論文Table11', '—']+[f"{chi['paper_table11'][k]:.2f}" for k in ['MLE_m','P90_m','LSR10_pct','LSR15_pct']],['已保存最佳權重：Train A／Test B+C',chi['N']]+[f'{chi[k]:.2f}' for k in ['MLE_m','P90_m','LSR10_pct','LSR15_pct']]])+'\n\n第二列由已保存權重的完整B+C預測重算，保留原有逐幀參考與運動限制。論文3.95m那次尚未找到完全對應的原始紀錄，因此列為論文引用值，沒有以1.69m結果冒充重現。此表兩份報告共用。')
  kr=[]
  for cam in ['1：下','3：前＋後＋下','3：左＋右＋下','5：全部']:kr.append([cam]+[f"{next(r for r in kosim['results'] if r['camera']==cam and r['height_m']==h)['MLE_m']:.2f}" for h in [100,300,600]])
  add(12,table(['相機輸入','100m MLE (m) ↓','300m MLE (m) ↓','600m MLE (m) ↓'],kr)+'\n\n重用已完成的KoSim模型與Path5預測，不重新訓練；本輪從預測座標及GPS標註重新計算WGS84距離，12組共14,228筆。Train=Path1、2、4，Validation=Path3，Test=Path5。此為原表各組歷史設定的整理：100／600m沿用各組既有設定，300m沿用共用流程，並非僅改高度的單因素消融；每組設定與來源詳見原始紀錄。此表兩份報告共用。')
  lines+=['','## 原始數據與執行方式','','- [本輪新增推論結果與逐幀CSV](%s/)。'%('訓練測試分開' if label=='clean' else '測試資料參與訓練'),'- [嘉義與KoSim原始座標、誤差及來源](共用資料集結果/)。','- [實驗對應與執行指令](實驗對應與執行方式.md)。','- Table1的其他方法是論文引用成績；Table2／4／5／6／9重用前輪同權重已驗證結果；Table3／7／8為本輪新增推論；Table10／11／12由現有逐幀預測重新統計。']
  (O/filename).write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 refresh()
 if (O/'final_audit/clean/FINISHED.json').exists() and (O/'final_audit/test_trained/FINISHED.json').exists():
  from final_audit.finalize_reports import apply
  apply()
