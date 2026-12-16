"""固定完整模型設定；執行 run.py 時自動對應本機資料路徑。"""
from pathlib import Path
import json,os
_PACKAGE=Path(__file__).resolve().parent
_city=os.environ.get('SELECTED_CITY','main')
_tokens={'@PACKAGE@':str(_PACKAGE),'@DATASET@':os.environ.get('SELECTED_DATASET',''), '@PREPARED@':os.environ.get('SELECTED_PREPARED',''), '@OUTPUT@':os.environ.get('SELECTED_OUTPUT',str(_PACKAGE/'output'))}
def _decode(value):
 if isinstance(value,dict):
  if set(value)=={'__path__'}:return Path(_decode(value['__path__']))
  return {k:_decode(v) for k,v in value.items()}
 if isinstance(value,list):return [_decode(v) for v in value]
 if isinstance(value,str):
  for key,replacement in _tokens.items():value=value.replace(key,replacement)
 return value
_settings=_decode(json.loads((_PACKAGE/'settings'/(_city+'.json')).read_text()))
for _k,_v in _settings.items():
 if _k.isupper():globals()[_k]=_v
os.environ.update(_settings.get('__environment__',{}))
DEVICE=os.environ.get('SELECTED_DEVICE','cuda:0')
OUTPUT_DIR=Path(_tokens['@OUTPUT@']);CHECKPOINT_DIR=OUTPUT_DIR/'checkpoints'
VISUAL_CHECKPOINT=CHECKPOINT_DIR/'visual_retrieval_A_only.pt'
TEMPORAL_CHECKPOINT=CHECKPOINT_DIR/'controlled_gtprior_forward3x6_continuous_waypoint_state_gru_A_only.pt'
LATEST_TEMPORAL_CHECKPOINT=CHECKPOINT_DIR/'controlled_gtprior_forward3x6_continuous_waypoint_state_gru_A_only_latest.pt'
FEATURE_CACHE_DIR=OUTPUT_DIR/'feature_cache'
