from pathlib import Path
import json
O=Path(__file__).resolve().parent

def read(p,default=None):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def refresh():
 for label in ['clean','test_trained']:
  D=O/label;res=read(D/'inference/RESULTS.json',{});stages=read(D/'inference/STAGES.json',{});title='Train／Test 分開：6.28m 權重' if label=='clean' else 'Test曾參與訓練：3.19m 權重';lines=['# v43 論文實驗表格：'+title,'','權重不變的表格採同一份checkpoint，完整八條Test路徑共1,482筆；Table5的1、2幀另外微調。所有顯示數值四捨五入至小數點兩位。','',('Test未參與這份來源權重或本輪訓練。' if label=='clean' else '來源權重用過全部1,482筆Test訓練；本檔結果不是獨立未見Test成績。')]
  def table(headers,items):
   lines.extend(['','| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|'])
   for row in items:lines.append('| '+' | '.join(str(v) for v in row)+' |')
  def vals(r,it=None):
   if not r:return ['待完成']*(4 if it else 3)
   z=[f"{r[k]:.2f}" for k in ['LSR3_pct','LSR15_pct','MLE_m']]
   if it:z.append(f"{r[it]:.2f}" if it in r else '待完成')
   return z
  lines+=['','## Table 1　定位結果','', '其他方法列出PDF引用值；v43列為本次實測，兩者的推論條件與計時範圍不同。']
  others=[('University-1652',15.11,33.15,10.32),('SUES-200',15.76,30.83,23.60),('InfoGeo',16.40,28.27,30.03),('DenseUAV',16.54,28.79,12.03),('GTA-UAV',27.96,28.43,12.91),('Bearing-UAV',89.36,8.61,5.10),('Bearing-UAV + WA',92.88,7.48,5.10)]
  full=res.get('full');table(['方法','LSR@15 (%) ↑','MLE (m) ↓','IT (ms) ↓'],[[n]+[f'{v:.2f}' for v in [lsr,mle,it]] for n,lsr,mle,it in others]+[['v43（本次實測）']+([f"{full[k]:.2f}" for k in ['LSR15_pct','MLE_m','IT_ms']] if full else ['待完成']*3)])
  lines+=['','## Table 2　固定權重的模組推論消融']
  table(['GRU','Kalman','Final Refine','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓','IT (ms) ↓'],[[g,k,f]+vals(res.get(n),'IT_ms') for n,g,k,f in [('no_gru','×','✓','✓'),('no_kalman','✓','×','✓'),('no_refine','✓','✓','×'),('full','✓','✓','✓')]])
  lines+=['','## Table 3　完整模型的各階段定位精度']
  table(['定位階段','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],[[n]+vals(stages.get(n)) for n in ['First Mean Shift','GRU-corrected measurement','Kalman posterior','Second Mean Shift']])
  lines+=['','## Table 4　第二次衛星搜尋中心']
  table(['搜尋中心','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],[[title]+vals(res.get(n)) for n,title in [('center_visual','Visual anchor'),('center_blend','Visual + Kalman（50/50）'),('full','Kalman posterior')]])
  lines+=['','## Table 5　顯式影格視窗（分別微調、持續保留GRU狀態）','', '1、2幀從此檔指定來源權重分別微調，最多2epochs，以非Test Val選checkpoint；3幀沿用來源權重。此表比較從指定權重出發的微調結果。']
  table(['輸入視窗','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓'],[[str(w)+' frame'+('s' if w>1 else '')]+vals(full if w==3 else read(D/f'frames{w}/RESULT.json')) for w in [1,2,3]])
  lines+=['','## Table 6　第二次候選 lattice 大小']
  table(['Lattice','LSR@3 (%) ↑','LSR@15 (%) ↑','MLE (m) ↓','Final IT (ms) ↓'],[[f'{g}×{g}']+vals(res.get('full' if g==5 else f'grid{g}'),'final_IT_ms') for g in [4,5,6,7,8]])
  lines+=['','IT：RTX3090、batch1，影像GPUtensor已載入後MobileNet到最終位置；衛星描述值與路線區域先準備，不計讀檔、離線建庫。Table6只計候選重建、rescoring、第二次MS。完整1482筆精度與計時分開執行；計時使用每條路徑前64幀、去掉各路徑前5幀warmup，GPU前後同步。','', '消融定義、來源PDF與資料使用條件見 `PAPER_TABLE_MAP.md`；每組原始JSON及逐幀CSV均保留。']
  (O/(label+'_tables.md')).write_text('\n'.join(lines)+'\n')
if __name__=='__main__':refresh()
