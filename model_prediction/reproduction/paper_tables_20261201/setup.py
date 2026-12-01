from pathlib import Path
import json,shutil
R=Path('/yh/study/uav-sat');O=Path(__file__).resolve().parent;B=R/'v43/experiments/clean_restart_20261130'
model=(B/'model.py').read_text().replace("  inputs=[(u+u1+u2)/3,u-u1,u-2*u1+u2,sat_context,visual_xy,previous5]", "  window=getattr(self,'frame_window',3)\n  avg=u if window==1 else ((u+u1)/2 if window==2 else (u+u1+u2)/3)\n  first=torch.zeros_like(u) if window==1 else u-u1\n  second=u-2*u1+u2 if window==3 else torch.zeros_like(u)\n  inputs=[avg,first,second,sat_context,visual_xy,previous5]")
engine=(B/'engine.py').read_text().replace('import math,json','import math,json,time')
needle="  heading=guide(search)+previous_heading;ix=gallery.forward18(search,heading,allowed);centers=gallery.xy[ix]-start"
engine=engine.replace(" for i in range(N):", " for i in range(N):\n  measuring=bool(cfg.get('measure_time',False))\n  if measuring:torch.cuda.synchronize();step_start=time.perf_counter()")
engine=engine.replace("u=visual.encode_uav(features[i:i+1]);", "u=visual.encode_uav(cfg['_backbone'](route['_raw_images'][i:i+1]) if measuring else features[i:i+1]);")
start=engine.index('  out=memory(');end=engine.index('\n  if training:',start)
original=engine[start:end];assert 'fi=gallery.indices(post[:2],5,allowed)' in original
new="""  if cfg.get('use_gru',True):out=memory(u,u1,u2,context,visual_xy+origin_offset,previous5,hidden)
  else:
   motion=start.new_tensor([[speed,0.,0.,0.]])
   out=dict(hidden=hidden,measurement=visual_xy+origin_offset,variance=start.new_full((1,2),16.),motion=motion,heading=start.new_zeros(1,1),previous5=torch.cat([motion,start.new_zeros(1,1)],dim=-1),correction=start.new_zeros(1,2))
  out['variance']=out['variance']*out['variance'].new_tensor(cfg.get('variance_scale',1.));measurement=out['measurement'][0]+start-origin_offset[0]
  if cfg.get('use_kalman',True):post,cov,gain=kalman.update(pred,priorP,measurement,out['variance'][0])
  else:post=torch.cat([measurement,pred[2:]]);cov=priorP;gain=start.new_zeros(4,2)
  grid=int(cfg.get('final_grid',5));center=post[:2]
  if cfg.get('final_center','kalman')=='visual':center=visual_xy[0]+start
  elif cfg.get('final_center')=='blend':center=.5*(visual_xy[0]+start+post[:2])
  if measuring:torch.cuda.synchronize();refine_start=time.perf_counter()
  if cfg.get('use_refine',True):
   fi=gallery.indices(center,grid,allowed);final_centers=gallery.xy[fi]-start;final_embedding=visual.encode_sat(gallery.features[fi]) if joint_visual else gallery.embedding[fi];final_scores=(u*final_embedding).sum(-1)/cfg.get('final_temperature',cfg.get('temperature',1.));fprob=final_scores.softmax(-1);refined=mean_shift(final_centers[None],fprob[None],(center-start)[None],cfg.get('final_bandwidth',cfg['bandwidth']),int(cfg.get('final_iterations',3)))[0]+start
  else:refined=post[:2]
  if measuring:torch.cuda.synchronize();step_end=time.perf_counter();it_ms=(step_end-step_start)*1000;refine_it_ms=(step_end-refine_start)*1000 if cfg.get('use_refine',True) else 0.
"""
engine=engine[:start]+new.rstrip()+engine[end:]
engine=engine.replace('final_center_x=float(post[0]),final_center_y=float(post[1])','final_center_x=float(center[0]),final_center_y=float(center[1])')
engine=engine.replace("final_grid=5,final_regular_5x5=bool(torch.unique(gallery.xy[fi][:,0]).numel()==5 and torch.unique(gallery.xy[fi][:,1]).numel()==5)","IT_ms=it_ms if measuring else 0.,final_IT_ms=refine_it_ms if measuring else 0.,final_grid=grid,final_regular_5x5=bool(grid==5) if cfg.get('use_refine',True) else False")
for label,weight,data in [('clean',R/'vAll_weight/v43_90K_clean_MLE_6p2837/model.pt',B/'data'),('test_trained',R/'vAll_weight/v43_90K_MLE_3p1893/model.pt',R/'v43/experiments/last_seven_tail_repair_20261129/data')]:
 D=O/label;D.mkdir(exist_ok=True);(D/'model.py').write_text(model);(D/'engine.py').write_text(engine);(D/'SOURCE.pt').symlink_to(weight);(D/'data').symlink_to(data.resolve(),target_is_directory=True)
 for n in ['DATA_AUDIT.json','FEATURE_CONTRACT.json']:shutil.copy2(B/n,D/n)
 (D/'SOURCE_PROVENANCE.json').write_text(json.dumps(dict(prior_Test_training_influence=label=='test_trained')))
 spec=json.loads((B/'CASES.json').read_text())['first_matching_kernel'];spec.update(epochs=2,numeric_candidates=[],lr=1e-7,projector_lr=1e-7,variance_lr=1e-7,walltime_s=7200,early_stop_min_epochs=2,early_stop_patience=2,allow_test_training=label=='test_trained')
 cases={f'frames{w}':dict(spec,frame_window=w) for w in [1,2]};(D/'CASES.json').write_text(json.dumps(cases,indent=2))
 run=(B/'run.py').read_text();run=run.replace("assert json.loads((O/'SOURCE_PROVENANCE.json').read_text())['prior_Test_training_influence'] is False", "assert json.loads((O/'SOURCE_PROVENANCE.json').read_text())['prior_Test_training_influence'] == spec['allow_test_training']\nif spec['allow_test_training']:\n train=train+test*16;info=dict(info,Train_N=sum(len(r['features']) for r in train),Test_identities_in_Train_N=1482,Test_repetitions=16)")
 run=run.replace("m.load_state_dict(source['memory']);vs={};gs={}","m.load_state_dict(source['memory']);m.frame_window=spec['frame_window'];cfg['frame_window']=spec['frame_window'];vs={};gs={}")
 run=run.replace("prior_Test_training_influence=False", "prior_Test_training_influence=spec['allow_test_training']")
 run=run.replace('assert min(branches)>0 and min(previous)>0 and min(heads.values())>0',"assert min(branches[[0,3,4,5]])>0 and min(previous)>0 and min(heads.values())>0")
 run=run.replace("Train_Test_identity_overlap_N=0));save", "Train_Test_identity_overlap_N=info['Test_identities_in_Train_N']));save")
 # Full baseline must use the requested window too; source eligibility is an inference-window baseline, not the original3-frame score.
 (D/'run.py').write_text(run)
 for f in ['model.py','engine.py','run.py']:compile((D/f).read_text(),str(D/f),'exec')
(O/'PAPER_TABLE_MAP.md').write_text('''# PDF (13) 主表對應

1. 主結果：本權重在90K1482筆Test；其他方法列為原論文引用資料，不冒充本次重跑。
2. 固定權重推論消融：去GRU／去Kalman／去FinalRefine／完整。去GRU使用初始Train速度的constant-motion、0轉向與固定正量測變異數；GRU所有heads均不執行。去Kalman直接使用量測位置。去Refine直接輸出posterior。
3. 同一完整路徑的4個階段座標，各自計算誤差。
4. 第二次搜尋中心visual、50/50blend、Kalman，其他設定相同。
5. 1、2幀版本從指定來源權重另行微調2epochs；3幀使用來源權重。GRU hidden保持跨幀。1幀差分為0；2幀二階差分為0。clean僅Train55423筆；test_trained沿用來源已含Test條件，另行微調Train+Test重複16次，不稱為獨立測試。checkpoint依非TestVal選擇。此表標示「分別微調」，不聲稱原論文完整訓練流程重現。
6. 最後lattice4/5/6/7/8，3iterations；第一次保持前向18候選。

IT為batch1、RTX3090、GPUtensor影像已載入之後，MobileNet到最終座標；地圖descriptor／corridor離線準備，不計讀檔與建庫。每條路徑首5幀作warmup，接續前64幀量測；GPU前後同步、perf_counter wall time。Table6僅final鄰域建立+rescoring+MS。timing獨立於完整1482筆精度pass。
''')
print(O)
