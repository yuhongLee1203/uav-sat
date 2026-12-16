"""固定完整模型：對應路徑、訓練或評估；不提供架構／消融選單。"""
from pathlib import Path
import argparse,csv,json,os,shutil,subprocess,sys
PACKAGE=Path(__file__).resolve().parent
VISUAL='visual_retrieval_A_only.pt'
TEMPORAL='controlled_gtprior_forward3x6_continuous_waypoint_state_gru_A_only.pt'

def prepare(city,dataset,output):
 target=output/'prepared';assets=PACKAGE/'assets'/city
 def replace(text):return text.replace('@DATASET@',str(dataset)).replace('@PREPARED@',str(target)).replace('@PACKAGE@',str(PACKAGE)).replace('@OUTPUT@',str(output))
 for source in assets.rglob('*'):
  if source.is_file():
   dest=target/source.relative_to(assets);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(replace(source.read_text()))
 missing=[]
 for route in ['train_01','test_01','test_02']:
  for row in csv.DictReader((target/'routes'/route/'manifest.csv').open()):
   if not Path(row['image_path']).is_file():missing.append(row['image_path'])
 meta=json.loads((target/'experiment.json').read_text())
 if not Path(meta['satellite_image']).is_file():missing.append(meta['satellite_image'])
 if missing:raise FileNotFoundError('資料集缺檔：'+str(missing[:5]))
 return target

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',required=True);p.add_argument('--output',required=True);p.add_argument('--weights-root');p.add_argument('--gpu',type=int,default=0);p.add_argument('--mode',choices=['train_eval','eval','check'],default='train_eval');p.add_argument('--city',choices=['all','citya','cityb','cityc','cityd'],default='all');p.add_argument('--episode',type=int,default=0,help=argparse.SUPPRESS);p.add_argument('--bind',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
 dataset=Path(a.dataset_root).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 if a.city=='all':
  if a.mode=='train_eval':
   shared=out/'shared';shared.mkdir(exist_ok=True)
   latest='controlled_gtprior_forward3x6_continuous_waypoint_state_gru_A_only_latest.pt'
   for episode in range(1,9):
    city=['citya','cityb','cityc','cityd'][(episode-1)%4]
    dest=out/city/'checkpoints';dest.mkdir(parents=True,exist_ok=True)
    if episode>1:
     for name in [VISUAL,TEMPORAL,latest]:shutil.copy2(shared/name,dest/name)
    cmd=[sys.executable,str(Path(__file__).resolve()),'--dataset-root',str(dataset),'--output',str(out),'--gpu',str(a.gpu),'--mode','train_eval','--city',city,'--episode',str(episode)]
    subprocess.run(cmd,check=True)
    for name in [VISUAL,TEMPORAL,latest]:shutil.copy2(dest/name,shared/name)
   for city in ['citya','cityb','cityc','cityd']:
    dest=out/city/'checkpoints';dest.mkdir(parents=True,exist_ok=True)
    for name in [VISUAL,TEMPORAL,latest]:shutil.copy2(shared/name,dest/name)
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--dataset-root',str(dataset),'--output',str(out),'--gpu',str(a.gpu),'--mode','eval','--city',city,'--bind'],check=True)
   return
  for city in ['citya','cityb','cityc','cityd']:
   cmd=[sys.executable,str(Path(__file__).resolve()),'--dataset-root',str(dataset),'--output',str(out),'--gpu',str(a.gpu),'--mode',a.mode,'--city',city]
   if a.weights_root:cmd+=['--weights-root',a.weights_root]
   subprocess.run(cmd,check=True)
  return
 cityout=out/a.city;prepared=prepare(a.city,dataset,cityout)
 os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),SELECTED_CITY=a.city,SELECTED_DATASET=str(dataset),SELECTED_PREPARED=str(prepared),SELECTED_OUTPUT=str(cityout),SELECTED_DEVICE='cpu' if a.mode=='check' else 'cuda:0')
 import config
 for path in [config.CHECKPOINT_DIR,config.FEATURE_CACHE_DIR]:path.mkdir(parents=True,exist_ok=True)
 if a.weights_root:
  weight=Path(a.weights_root).resolve()/a.city
  for name in [VISUAL,TEMPORAL]:
   src=weight/name;dst=config.CHECKPOINT_DIR/name
   if not src.is_file():raise FileNotFoundError(src)
   if src!=dst:shutil.copy2(src,dst)
 import robust_tracker as tracker
 device=tracker.resolve_device()
 if a.mode=='check':
  if a.weights_root:
   tracker.load_temporal_model(device)
   tracker.FrozenVisualLocalizer(device)
  print(a.city+': data paths and fixed full-model configuration OK');return
 if a.bind:
  import torch,visual_localizer as vl
  checkpoint=torch.load(config.VISUAL_CHECKPOINT,map_location='cpu');model=vl.AllMapGeoCLIP().to(device);vl._validate_visual_provenance(checkpoint);vl._load_task_specific_state(model,checkpoint['model']);route=vl.RouteDataset(config.ROUTE_ROOTS[0],train=False)
  checkpoint['gallery']=vl._build_satellite_backbone_gallery(model,route.origin_lat,route.origin_lon,device);checkpoint.update(origin_lat=float(route.origin_lat),origin_lon=float(route.origin_lon),gallery_city=a.city,shared_abcd_weights=True);torch.save(checkpoint,config.VISUAL_CHECKPOINT)
 if a.episode:
  import torch
  args=argparse.Namespace(visual_epochs=a.episode*5,temporal_epochs=a.episode*12,jitter_m=8.,patience=20,reuse_visual=False,resume_visual=a.episode>1,resume_temporal=a.episode>1)
  tracker.train_pipeline(args,device)
  payload=torch.load(config.LATEST_TEMPORAL_CHECKPOINT,map_location='cpu');torch.save({'architecture':payload['architecture'],'model':payload['model'],'training_protocol':'ABCD_shared_city_episodic'},config.TEMPORAL_CHECKPOINT)
  return
 if a.mode=='train_eval':
  args=argparse.Namespace(visual_epochs=config.VISUAL_EPOCHS,temporal_epochs=config.TEMPORAL_EPOCHS,jitter_m=config.LOCAL_PRIOR_JITTER_M,patience=config.EARLY_STOP_PATIENCE,reuse_visual=bool(a.weights_root),resume_visual=False,resume_temporal=False)
  tracker.train_pipeline(args,device)
 tracker.eval_pipeline(device)
if __name__=='__main__':main()
