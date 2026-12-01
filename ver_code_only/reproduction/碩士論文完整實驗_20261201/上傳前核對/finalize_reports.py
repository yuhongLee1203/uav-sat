from pathlib import Path
import json,re
O=Path(__file__).resolve().parent;root=O.parent
names={'clean':'訓練測試分開_完整實驗表格.md','test_trained':'測試資料參與訓練_完整實驗表格.md'}
def apply():
 for label,filename in names.items():
  times=json.loads((O/label/'計時摘要.json').read_text());p=root/filename;section=None;out=[]
  for line in p.read_text().splitlines():
   match=re.match(r'## Table (\d+)',line)
   if match:section=int(match.group(1))
   if line.startswith('|'):
    parts=[x.strip() for x in line.strip('|').split('|')];key=None;column='IT_ms'
    if section==1 and parts[0]=='v43（本次實測）':key='full'
    if section in [2,3] and parts[0] in ['✓','×']:
     key={('×','✓','✓'):'no_gru',('✓','×','✓'):'no_kalman',('✓','✓','×'):'no_refine',('✓','✓','✓'):'full',('×','×','×'):'baseline',('✓','×','×'):'gru_only',('×','✓','×'):'kalman_only',('×','×','✓'):'refine_only'}[tuple(parts[:3])]
    if section==9 and re.fullmatch('[4-8]×[4-8]',parts[0]):
     g=int(parts[0][0]);key='full' if g==5 else 'grid%d'%g;column='final_IT_ms'
    if key:parts[-1]='%.2f'%times[key][column];line='| '+' | '.join(parts)+' |'
   out.append(line)
  text='\n'.join(out)+'\n';text=text.replace('IT沿用Table2的輸入與同步計時範圍，但為本輪獨立量測，不能視為可精確相加的固定模組成本。','Table1／2／3／9的IT統一採本輪補測結果，逐筆紀錄見[逐筆計時核對](上傳前核對/README.md)。模組間有資料與搜尋依賴，時間不視為可精確相加的固定成本。')
  text+='\n[上傳前逐表核對與缺項狀態](表格完成狀態.md) · [IT原始紀錄](上傳前核對/README.md)\n';p.write_text(text)
if __name__=='__main__':apply()
