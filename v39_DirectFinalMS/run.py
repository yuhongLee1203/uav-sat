"""嘉義資料：固定完整模型，保留同一份訓練與推論實作。"""
from pathlib import Path
import argparse,os,shutil

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True);p.add_argument('--output',required=True);p.add_argument('--weights-root');p.add_argument('--gpu',type=int,default=0);p.add_argument('--mode',choices=['train_eval','eval','check'],default='train_eval');a=p.parse_args()
 dataset=Path(a.dataset_root).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),SELECTED_CITY='main',SELECTED_DATASET=str(dataset),SELECTED_OUTPUT=str(out),SELECTED_DEVICE='cpu' if a.mode=='check' else 'cuda:0')
 import config
 for path in [config.SAT_IMAGE,config.SAT_JSON]+[r/'sensor_with_yaw.json' if (r/'sensor_with_yaw.json').exists() else r/'sensor.json' for r in config.ROUTE_ROOTS]:
  if not path.is_file():raise FileNotFoundError(path)
 for path in [config.CHECKPOINT_DIR,config.FEATURE_CACHE_DIR]:path.mkdir(parents=True,exist_ok=True)
 if a.weights_root:
  weights=Path(a.weights_root).resolve()
  for name in ['visual_retrieval_A_only.pt','controlled_gtprior_forward3x6_continuous_waypoint_state_gru_A_only.pt']:
   src=weights/name;dst=config.CHECKPOINT_DIR/name
   if not src.is_file():raise FileNotFoundError(src)
   if src!=dst:shutil.copy2(src,dst)
 import robust_tracker as tracker
 device=tracker.resolve_device()
 if a.mode=='check':
  if a.weights_root:
   tracker.load_temporal_model(device)
   tracker.FrozenVisualLocalizer(device)
  print('Data paths and fixed full-model configuration OK');return
 if a.mode=='train_eval':
  args=argparse.Namespace(visual_epochs=config.VISUAL_EPOCHS,temporal_epochs=config.TEMPORAL_EPOCHS,jitter_m=config.LOCAL_PRIOR_JITTER_M,patience=config.EARLY_STOP_PATIENCE,reuse_visual=bool(a.weights_root),resume_visual=False,resume_temporal=False)
  tracker.train_pipeline(args,device)
 tracker.eval_pipeline(device)
if __name__=='__main__':main()
