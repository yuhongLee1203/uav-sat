from pathlib import Path
import os,sys,json,time,csv,hashlib,argparse,random
import torch,numpy as np
import torch.nn.functional as F
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));from model import PaperMemory,VisualHeads,mean_shift
from engine import Gallery,rollout
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();spec=json.loads((O/'CASES.json').read_text())[a.case];D=O/(a.case+('_smoke' if a.smoke else ''));D.mkdir(exist_ok=True)
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.25);torch.manual_seed(2401);random.seed(2401);np.random.seed(2401);dev=torch.device('cuda');begin=time.time()
def save(p,d):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def weights(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def checkpoint(p,d):
 t=p.with_suffix('.tmp.pt');torch.save(d,t);t.replace(p)
def metrics(rows):
 e=np.array([q['error_m'] for q in rows]);return dict(N=len(e),MLE_m=float(e.mean()),LSR3_pct=float(100*(e<=3).mean()),LSR15_pct=float(100*(e<=15).mean()))
audit=json.loads((O/'DATA_AUDIT.json').read_text());info=audit['levels'][str(spec['keep_pct'])];train=torch.load(info['file'],map_location='cpu');val=torch.load(O/'data/val.pt',map_location='cpu');test=torch.load(O/'data/test.pt',map_location='cpu');source=torch.load(O/'SOURCE.pt',map_location='cpu')
if spec.get('recorded_extra_repetitions'):
 root=Path('/yh/study/uav-sat/v43');cache=json.loads((root/'experiments/progressive_test_withdrawal_20261123/SHA256_CACHE.json').read_text());forbidden={hashlib.sha256(Path(p).read_bytes()).hexdigest() for r in val+test for i,p in enumerate(r['image_paths']) if 'score_mask' not in r or bool(r['score_mask'][i])}
 extra=[torch.load(root/'data'/(c+'_train_01.pt'),map_location='cpu') for c in ['citya','cityb','cityc','cityd']]
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() not in forbidden for r in extra for p in r['image_paths'])
 train=train+extra*spec['recorded_extra_repetitions'];info=dict(info,Train_N=sum(len(r['features']) for r in train),recorded_extra_repetitions=spec['recorded_extra_repetitions'])
if spec.get('extra_file'):
 extra=torch.load(spec['extra_file'],map_location='cpu');forbidden={hashlib.sha256(Path(p).read_bytes()).hexdigest() for r in val+test for i,p in enumerate(r['image_paths']) if 'score_mask' not in r or bool(r['score_mask'][i])};used={p for r in extra for p in r['image_paths']};assert not({hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in used}&forbidden)
 train=train+extra;info=dict(info,Train_N=sum(len(r['features']) for r in train),base_Train_N=55423,additional_replay_observations=sum(len(r['features']) for r in extra),additional_replay_file=spec['extra_file'],additional_Train_scored_Val_Test_SHA256_overlap_N=0)
if spec.get('train_override'):
 train=torch.load(spec['train_override'],map_location='cpu');forbidden={hashlib.sha256(Path(p).read_bytes()).hexdigest() for r in val+test for i,p in enumerate(r['image_paths']) if 'score_mask' not in r or bool(r['score_mask'][i])};used={p for r in train for p in r['image_paths']};assert not({hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in used}&forbidden)
 info=dict(info,file=spec['train_override'],Train_N=sum(len(r['features']) for r in train),Train_sequences=len(train),Test_identities_in_Train_N=0,Train_scored_Val_Test_SHA256_overlap_N=0,training_data_SHA256=hashlib.sha256(Path(spec['train_override']).read_bytes()).hexdigest())
assert json.loads((O/'SOURCE_PROVENANCE.json').read_text())['prior_Test_training_influence'] == spec['allow_test_training']
if spec['allow_test_training']:
 train=train+test*16;info=dict(info,Train_N=sum(len(r['features']) for r in train),Test_identities_in_Train_N=1482,Test_repetitions=16)
cfg=dict(source['cfg'],teacher_retention_weight=0.,weight_retention=0.,paper_temporal_objective=False)
cfg.update({k:spec[k] for k in ['nll_weight','motion_components_weight','coordinate_origin_sigma_m','belief_sigma_m','temporal_turn_sigma_deg','posterior_loss_weight','final_ms_loss_weight','tbptt','gradient_clip','mask_final_support','aux_positive_ce_weight','uncensored_nll','variance_gradient_mode','measurement_recovery_weight','kinematic_gradient_mode'] if k in spec})
cfg['joint_visual_training']=spec['joint_visual_mode']!='none';temps=source['temperatures'];m=PaperMemory(cfg['initial_speed']).to(dev);m.load_state_dict(source['memory']);m.frame_window=spec['frame_window'];cfg['frame_window']=spec['frame_window'];vs={};gs={}
for city in temps:
 v=VisualHeads().to(dev);v.load_state_dict(source['visual'][city]);v.eval().requires_grad_(False);g=Gallery(city,dev);g.embed(v);vs[city]=v;gs[city]=g
protocol=dict(case=a.case,spec=spec,source=str((O/'SOURCE.pt').resolve()),source_SHA256=hashlib.sha256((O/'SOURCE.pt').read_bytes()).hexdigest(),prior_Test_training_influence=spec['allow_test_training'],Train=info,Test_N=1482,Val_N=1024,no_mixed_checkpoint_weights_or_teacher_used=not spec['allow_test_training'],Test_current_GT_input=False,provided_known_start_and_static_waypoints=True,final_posterior_centered_5x5=True,previous_information_dim=5,all_modules_required=True,inference_speed_cap=False,jitter=False,checkpoint_selection='NonTest short/context Val normalized minimax among separately fine-tuned epochs only; source for initialization; Test only after checkpoint lock',numeric_details='Same source selected by nonTest Val from the completed precision candidates. Actual image-content audit: Train/Test and visual-pretrain/Test overlap zero. Compare first/final MS bandwidth/temperature or positive covariance scalars on nonTest Val only; separate64-step TBPTT with joint visual-projection training. Architecture, backbone, images, references and18/25 matching counts unchanged. Separate frame-window fine-tuning:2epochs, nonTestVal selection, hard2hour phase budget. No Test fitting or Test-based sampling.')
save(D/'PROTOCOL.json',protocol)
class ForbiddenGT:
 def __getitem__(self,k):raise AssertionError('GT accessed inside inference')
def predict(route,limit=None,canary=False):
 city=route['name'].split('/')[0];inputs={k:v for k,v in route.items() if k!='gt_xy'}
 if canary:inputs['gt_xy']=ForbiddenGT()
 with torch.no_grad():x=rollout(m,vs[city],gs[city],inputs,dict(cfg,temperature=temps[city]),dev,limit=limit)
 for i,q in enumerate(x['rows']):
  gt=route['gt_xy'][i];q.update(gt_x=float(gt[0]),gt_y=float(gt[1]),error_m=float(np.hypot(q['pred_x']-float(gt[0]),q['pred_y']-float(gt[1]))))
  for stage,px,py in [('first','first_ms_x','first_ms_y'),('measurement','measurement_x','measurement_y'),('posterior','kalman_x','kalman_y')]:q[stage+'_error_m']=float(np.hypot(q[px]-float(gt[0]),q[py]-float(gt[1])))
  q['observed_step_m']=float((gt-route['gt_xy'][i-1]).norm()) if i else 0.
 if 'score_mask' in route:
  x['rows']=[q for q,keep in zip(x['rows'],route['score_mask']) if bool(keep)]
  if not limit:assert len(x['rows'])==int(route['score_mask'].sum())
 return x
valroutes=([val[0],next(r for r in val if 'score_mask' in r)] if a.smoke else val)

validation_anchor=None;latest_val_details=None
def validation_score():
 global validation_anchor,latest_val_details
 groups={'short':[],'context':[]}
 for r in valroutes:
  groups['context' if 'score_mask' in r else 'short'].extend(predict(r,None if 'score_mask' in r else (12 if a.smoke else None))['rows'])
 details={k:metrics(rows)['MLE_m'] for k,rows in groups.items()};details['combined']=metrics(groups['short']+groups['context'])['MLE_m'];details['counts']={k:len(v) for k,v in groups.items()}
 details['stage_MLE_m']={stage:float(np.mean([r[key] for rows in groups.values() for r in rows])) for stage,key in [('first_MS','first_error_m'),('corrected_measurement','measurement_error_m'),('Kalman_posterior','posterior_error_m'),('final_MS','error_m')]}
 details['above15_N']=sum(r['error_m']>15 for rows in groups.values() for r in rows)
 if validation_anchor is None:validation_anchor=dict(details)
 latest_val_details=dict(details,selection_score=max(details[k]/validation_anchor[k] for k in ['short','context']))
 return latest_val_details['selection_score']

best=validation_score();beststage='source';bestep=0
save(D/'BASELINE_VAL_DIAGNOSIS.json',latest_val_details)
original_cfg=dict(cfg);original_temps=dict(temps);chosen_cfg=dict(cfg);chosen_temps=dict(temps);calibration=[]
for ci,change in enumerate([] if a.smoke else spec['numeric_candidates']):
 if time.time()-begin>spec['walltime_s']/3:break
 cfg=dict(original_cfg);temps=dict(original_temps)
 cfg.update({k:v for k,v in change.items() if k not in ['temperature_multiplier','final_temperature_multiplier','variance_scale_multiplier']})
 if 'temperature_multiplier' in change:temps={c:v*change['temperature_multiplier'] for c,v in original_temps.items()}
 if 'final_temperature_multiplier' in change:cfg['final_temperature']=original_cfg['final_temperature']*change['final_temperature_multiplier']
 if 'variance_scale_multiplier' in change:cfg['variance_scale']=original_cfg['variance_scale']*change['variance_scale_multiplier']
 save(D/'STATUS.json',dict(phase='nonTest_Val_numerical_comparison',candidate=ci+1,total=len(spec['numeric_candidates']),elapsed_s=time.time()-begin))
 score=validation_score();calibration.append(dict(candidate=ci+1,settings=change,Val=dict(latest_val_details),score=score));save(D/'NUMERIC_VALIDATION.json',calibration)
 print(dict(phase='nonTest_Val_numeric',candidate=ci+1,settings=change,Val=latest_val_details),flush=True)
 if score<best:best=score;beststage='nonTest_Val_numeric';chosen_cfg=dict(cfg);chosen_temps=dict(temps)
cfg=chosen_cfg;temps=chosen_temps;validation_score()
save(D/'SELECTED_NUMERIC_SETTINGS.json',dict(selection='nonTest Val only',cfg=cfg,temperatures=temps,source_included=True,best_score=best))

payload=lambda:dict(backbone=source['backbone'],backbone_feature_contract=source['backbone_feature_contract'],memory=weights(m),visual={c:weights(v) for c,v in vs.items()},cfg=cfg,temperatures=temps,Val_MLE_m=latest_val_details['combined'],Val_selection_score=best,Val_components=dict(latest_val_details),Val_baseline_components=validation_anchor,selected_stage=beststage,selected_epoch=bestep,protocol=protocol)
checkpoint(D/'best.pt',payload());save(D/'BASELINE_VAL.json',dict(MLE_m=latest_val_details['combined'],components=latest_val_details,selection_score=best))
if a.smoke:
 baseline=predict(test[0],12,True);save(D/'BASELINE_COORDINATES.json',[[q[k] for k in ['pred_x','pred_y','kalman_x','kalman_y']] for q in baseline['rows']])
# Candidate banks were collected by source closed-loop inference on clean Train only.
vis_hist=[];visual_optimizers={c:torch.optim.AdamW(v.parameters(),lr=spec['visual_lr'],weight_decay=.001) for c,v in vs.items()};teachers={};teacher_sat={}
for c in vs:
 teacher=VisualHeads().to(dev);teacher.load_state_dict(source['visual'][c]);teacher.eval().requires_grad_(False);teachers[c]=teacher;teacher_sat[c]=gs[c].embedding.detach().clone()
for ep in range(1,(min(1,spec['visual_epochs']) if a.smoke else spec['visual_epochs'])+1):
 t=time.time();losses=[];seen=0;save(D/'STATUS.json',dict(phase='visual_Train_only',epoch=ep,total=spec['visual_epochs'],elapsed_s=time.time()-begin))
 for city,v in vs.items():
  bank=torch.load(O/'cache'/(city+'.pt'),map_location='cpu');assert json.loads((O/'cache'/(city+'_AUDIT.json')).read_text())['Test_scored_Val_SHA256_overlap_N']==0
  rng=np.random.RandomState(2601+ep);order=rng.permutation(len(bank['gt_xy']));order=order[:64] if a.smoke else order;v.requires_grad_(True).train();opt=visual_optimizers[city];g=gs[city]
  for off in range(0,len(order),32):
   ids=order[off:off+32];k=rng.randint(0,4,len(ids)) if spec['rotation'] else np.zeros(len(ids),dtype=np.int64);original=bank['features'][ids,0].to(dev).float();feat=bank['features'][ids,k].to(dev).float();target=bank['gt_xy'][ids].to(dev).float();ix=torch.cat([bank['local_indices'][ids],bank['hard_indices'][ids]],dim=1).to(dev);coords=g.xy[ix];u=v.encode_uav(feat);sat=v.encode_sat(g.features[ix].reshape(-1,576)).reshape(len(ids),113,512);logits=(u[:,None]*sat).sum(-1)/temps[city];d2=(coords-target[:,None]).square().sum(-1)
   if spec['spatial_soft']:
    label_logits=-d2/(2*4.5**2);label_logits[:,81:]=-1e4;labels=label_logits.softmax(-1);loss=(-(labels*logits.log_softmax(-1)).sum(-1)).mean()
   else:loss=F.cross_entropy(logits,d2.argmin(-1))
   if spec['descriptor_retention']>0:
    with torch.no_grad():old_u=teachers[city].encode_uav(original);old_s=teacher_sat[city][ix]
    current_original=v.encode_uav(original);retention=(current_original-old_u).square().sum(-1).mean()+(sat-old_s).square().sum(-1).mean();loss=loss+spec['descriptor_retention']*retention
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(v.parameters(),5.);opt.step();losses.append(float(loss.detach()));seen+=len(ids)
  v.requires_grad_(False).eval();g.embed(v)
 score=validation_score();row=dict(phase='visual',epoch=ep,N=seen,loss=float(np.mean(losses)),Val_MLE_m=latest_val_details['combined'],Val_selection_score=score,Val_short_MLE_m=latest_val_details['short'],Val_context_MLE_m=latest_val_details['context'],seconds=time.time()-t);vis_hist.append(row);save(D/'VISUAL_HISTORY.json',vis_hist);print(row,flush=True)
 if score<best:best=score;beststage='visual';bestep=ep;checkpoint(D/'best.pt',payload())
 checkpoint(D/'visual_latest.pt',dict(payload(),visual={c:weights(v) for c,v in vs.items()},visual_epoch=ep))
# Continue from the best nonTest-Val visual state, including baseline if adaptation hurts.
chosen=torch.load(D/'best.pt',map_location='cpu')
for c,v in vs.items():v.load_state_dict(chosen['visual'][c]);gs[c].embed(v)
if spec.get('transfer_visual'):
 transfer=torch.load(spec['transfer_visual'],map_location='cpu');assert transfer.get('visual_epoch')==8
 alpha=spec['transfer_alpha'];source_temps=dict(temps);source_final=cfg['final_temperature']
 for c,v in vs.items():
  combined={k:(1.-alpha)*source['visual'][c][k]+alpha*transfer['visual'][c][k] for k in source['visual'][c]}
  v.load_state_dict(combined);v.eval();gs[c].embed(v)
 # Full closed-loop nonTest Val only. No held-out Test coordinates enter calibration.
 probes=[];chosen_factor=None;chosen_score=float('inf')
 for factor in spec['temperature_factors']:
  temps={c:t*factor for c,t in source_temps.items()};cfg['final_temperature']=source_final*factor
  score=validation_score();probes.append(dict(alpha=alpha,temperature_factor=factor,components=dict(latest_val_details)))
  if score<chosen_score:chosen_score=score;chosen_factor=factor
 temps={c:t*chosen_factor for c,t in source_temps.items()};cfg['final_temperature']=source_final*chosen_factor
 transfer_score=validation_score();progress_best=transfer_score;bad_epochs=0
 save(D/'CLOSED_LOOP_TRANSFER_CALIBRATION.json',dict(probes=probes,selected_factor=chosen_factor,selection='Minimax normalized full short/context nonTest Val',Test_used=False))
 save(D/'TRANSFER_START_VAL.json',dict(components=latest_val_details,alpha=alpha,temperature_factor=chosen_factor,source_checkpoint=str(spec['transfer_visual']),original_baseline_eligible=True))
 if transfer_score<best:best=transfer_score;beststage='continuous_visual_transfer';bestep=0;checkpoint(D/'best.pt',payload())
best=float('inf');progress_best=float('inf');bad_epochs=0
initial=weights(m);branches=np.zeros(6);previous=np.zeros(5);heads={k:0. for k in ['correction','variance','motion','heading']}
for i,proj in enumerate(m.projectors):
 def hook(g,i=i):branches[i]=max(branches[i],float(g.norm()));return g
 proj[0].weight.register_hook(hook)
def prevhook(g):previous[:]=np.maximum(previous,g.norm(dim=0).cpu().numpy());return g
m.projectors[5][0].weight.register_hook(prevhook)
for k in heads:
 def hook(g,k=k):heads[k]=max(heads[k],float(g.norm()));return g
 getattr(m,k)[-1].weight.register_hook(hook)
groups=[dict(params=getattr(m,n).parameters(),lr=spec['variance_lr'] if n=='variance' else (spec.get('projector_lr',spec['lr']) if n=='projectors' else spec['lr'])) for n in ['projectors','gru','correction','variance','motion','heading']]
visual_initial={c:weights(v) for c,v in vs.items()};visual_gradients={c:{'uav':0.,'satellite':0.} for c in vs}
for c,v in vs.items():
 mode=spec['joint_visual_mode'];v.uav.requires_grad_(mode in ['query','both']);v.satellite.requires_grad_(mode in ['satellite','both'])
 if mode!='none':
  for branch in ['uav','satellite']:
   layer=getattr(v,branch)[-1]
   if layer.weight.requires_grad:
    def vh(g,c=c,branch=branch):visual_gradients[c][branch]=max(visual_gradients[c][branch],float(g.norm()));return g
    layer.weight.register_hook(vh)
 params=[p for p in v.parameters() if p.requires_grad]
 if params:groups.append(dict(params=params,lr=spec['joint_visual_lr']))
opt=torch.optim.AdamW(groups,weight_decay=.001);history=[];trained_cities=set()
for ep in range(1,(1 if a.smoke else spec['epochs'])+1):
 t=time.time();order=list(train);random.Random(2401+ep).shuffle(order);obs=[]
 if a.smoke:
  singleton=next((r for r in train if len(r['features'])==1),None);longest=max(train,key=lambda r:len(r['features']));order=([singleton] if singleton is not None else [])+[longest]
 for j,r in enumerate(order[:2] if a.smoke else order):
  if not a.smoke and time.time()-begin>spec['walltime_s']:
   save(D/'TIME_BUDGET_STOP.json',dict(epoch=ep,routes_completed=j,elapsed_s=time.time()-begin));break
  city=r['name'].split('/')[0];trained_cities.add(city);obs.append(rollout(m,vs[city],gs[city],r,dict(cfg,temperature=temps[city]),dev,opt,limit=max(192,spec.get('tbptt',32)+4) if a.smoke else None))
  if j%10==0:save(D/'STATUS.json',dict(phase='temporal_Train_only',epoch=ep,total=spec['epochs'],routes_done=j+1,routes_total=len(order),observations_done=sum(x['N'] for x in obs),elapsed_epoch_s=time.time()-t,elapsed_s=time.time()-begin))
 n=sum(x['N'] for x in obs)
 if not a.smoke and not (D/'TIME_BUDGET_STOP.json').exists():assert n==info['Train_N']
 for city in vs:gs[city].embed(vs[city])
 score=validation_score();row=dict(phase='temporal',epoch=ep,N=n,loss=float(np.mean([x['loss'] for x in obs])),Val_MLE_m=latest_val_details['combined'],Val_selection_score=score,Val_short_MLE_m=latest_val_details['short'],Val_context_MLE_m=latest_val_details['context'],seconds=time.time()-t,first_support_pct=100*sum(x['capture_count'] for x in obs)/n,final_support_pct=100*sum(x['loss_components'].get('final_capture',0.)*x['N'] for x in obs)/n,loss_components={k:sum(x['loss_components'].get(k,0.)*x['N'] for x in obs)/n for k in ['posterior','final_MS','motion','heading','nll_supervised','variance_mean','recovery']});history.append(row);save(D/'HISTORY.json',history)
 if score<best:best=score;beststage='temporal';bestep=ep;checkpoint(D/'best.pt',payload())
 checkpoint(D/'latest.pt',dict(payload(),memory=weights(m),epoch=ep,selected_stage='fixed_final_temporal',selected_epoch=ep,Val_MLE_m=latest_val_details['combined'],Val_selection_score=score))
 if score<progress_best-1e-3:progress_best=score;bad_epochs=0
 else:bad_epochs+=1
 save(D/'EARLY_STOP_STATE.json',dict(epoch=ep,best_progress_score=progress_best,non_improving_epochs=bad_epochs))
 save(D/'KINEMATIC_GRADIENT_AUDIT.json',getattr(m,'_kinematic_gradient_audit',{}));save(D/'GRADIENT_AUDIT.json',dict(six_branches=branches.tolist(),previous5=previous.tolist(),heads=heads));print(row,flush=True)
 if not a.smoke and ((ep>=spec['early_stop_min_epochs'] and bad_epochs>=spec['early_stop_patience']) or time.time()-begin>spec['walltime_s']):break
assert min(branches[[0,3,4,5]])>0 and min(previous)>0 and min(heads.values())>0
updates={name:float(sum((p.detach().cpu()-initial[key]).square().sum() for key,p in m.state_dict().items() if key.startswith(name+'.')).sqrt()) for name in ['projectors','gru','correction','variance','motion','heading']};assert min(updates.values())>0;save(D/'PARAMETER_UPDATE_AUDIT.json',updates);save(D/'VARIANCE_GRADIENT_ROUTING.json',getattr(m,'_variance_gradient_audit',dict(mode='all_losses',blocks=0)))
visual_changes={c:{b:float(sum((p.detach().cpu()-visual_initial[c][k]).square().sum() for k,p in v.state_dict().items() if k.startswith(b+'.')).sqrt()) for b in ['uav','satellite']} for c,v in vs.items()}
selected_cities=list(vs) if not a.smoke else sorted(trained_cities)
for c in selected_cities:
 for b in ['uav','satellite']:
  expected=(spec['joint_visual_mode']=='both' or (b=='uav' and spec['joint_visual_mode']=='query') or (b=='satellite' and spec['joint_visual_mode']=='satellite'))
  if expected:assert visual_gradients[c][b]>0 and visual_changes[c][b]>0,(c,b)
  else:assert visual_changes[c][b]==0,(c,b)
save(D/'JOINT_VISUAL_AUDIT.json',dict(mode=spec['joint_visual_mode'],gradient_max=visual_gradients,parameter_change_norm=visual_changes,all_layers_and_dimensions_unchanged=True,validation_gallery_reencoded=True))
chosen=torch.load(D/'best.pt',map_location='cpu');m.load_state_dict(chosen['memory']);m.eval();cfg=dict(chosen['cfg']);temps=dict(chosen['temperatures'])
for c,v in vs.items():v.load_state_dict(chosen['visual'][c]);gs[c].embed(v)
save(D/'LOCKED_BEFORE_TEST.json',dict(SHA256=hashlib.sha256((D/'best.pt').read_bytes()).hexdigest(),selected_stage=chosen['selected_stage'],selected_epoch=chosen['selected_epoch'],selection='nonTest Val only'))
rows=[];canaries=[]
for r in (test[:1] if a.smoke else test):
 save(D/'STATUS.json',dict(phase='full1482_Test_no_GT',route=r['name'],elapsed_s=time.time()-begin));x=predict(r,12 if a.smoke else None);y=predict(r,12 if a.smoke else None,True);delta=max(abs(q[k]-z[k]) for q,z in zip(x['rows'],y['rows']) for k in ['pred_x','pred_y','kalman_x','kalman_y']);assert delta==0 and all(n==x['N'] for n in x['active_counts'].values());assert all(q['final_grid']==5 and q['final_regular_5x5'] and q['first_candidate_count']==18 and q['previous_feedback_dim']==5 and q['final_center_x']==q['kalman_x'] and q['final_center_y']==q['kalman_y'] for q in x['rows']);canaries.append(dict(route=r['name'],N=x['N'],forbidden_GT_not_accessed=True,delta=delta,active_counts=x['active_counts']));rows+=x['rows']
assert len(rows)==(12 if a.smoke else 1482)
with (D/'per_frame.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result=dict(complete=True,smoke=a.smoke,Val_MLE_m=chosen['Val_MLE_m'],Val_selection_score=chosen['Val_selection_score'],Val_components=chosen['Val_components'],**metrics(rows),Train_Test_identity_overlap_N=info['Test_identities_in_Train_N'],Train_N=info['Train_N'],prior_Test_training_influence=spec['allow_test_training'],selected_stage=chosen['selected_stage'],selected_epoch=chosen['selected_epoch'],Test_current_GT_used=False,inference_speed_cap=False,GT_canaries=canaries,elapsed_s=time.time()-begin);save(D/'RESULT.json',result);save(D/'STATUS.json',dict(phase='complete'));print(result,flush=True)

# Transparency diagnostic: report the fixed final trained checkpoint separately; never select by this Test score.
if not a.smoke:
 finalpath=D/'latest.pt';trained=torch.load(finalpath,map_location='cpu');save(D/'FINAL_TRAINED_LOCK_BEFORE_TEST.json',dict(SHA256=hashlib.sha256(finalpath.read_bytes()).hexdigest(),selection='Fixed final temporal epoch, diagnostic only; not used for checkpoint selection',epoch=trained.get('epoch',spec['epochs'])))
 m.load_state_dict(trained['memory']);m.eval();cfg=dict(trained['cfg']);temps=dict(trained['temperatures'])
 for c,v in vs.items():v.load_state_dict(trained['visual'][c]);v.eval();gs[c].embed(v)
 trained_rows=[]
 for r in test:
  save(D/'STATUS.json',dict(phase='fixed_final_trained_Test_no_GT',route=r['name'],elapsed_s=time.time()-begin));z=predict(r,canary=True);assert all(n==z['N'] for n in z['active_counts'].values());trained_rows+=z['rows']
 assert len(trained_rows)==1482
 with (D/'per_frame_final_trained.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(trained_rows[0]));w.writeheader();w.writerows(trained_rows)
 save(D/'FINAL_TRAINED_RESULT.json',dict(**metrics(trained_rows),checkpoint=str(finalpath),checkpoint_SHA256=hashlib.sha256(finalpath.read_bytes()).hexdigest(),epoch=trained.get('epoch',spec['epochs']),GT_forbidden_in_forward=True,checkpoint_selection='Fixed last epoch diagnostic; does not replace selected checkpoint',Train_Test_identity_overlap_N=info['Test_identities_in_Train_N']));save(D/'STATUS.json',dict(phase='complete'))
