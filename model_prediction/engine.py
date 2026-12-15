from pathlib import Path
import math,json
import numpy as np
import torch
import torch.nn.functional as F
from model import mean_shift,CovarianceKalman
from ordered_reference import OrderedReference
from head_targets import motion_component_targets,nonstationary_heading_weight
O=Path(__file__).resolve().parent

def coordinate_loss(pred,target,cfg):
 # Train-only metric alignment. All inference coordinates and architecture unchanged.
 if cfg.get('coordinate_objective','axis_huber')=='axis_huber':return F.smooth_l1_loss(pred,target)
 distance=((pred-target).square().sum(-1)+1e-6).sqrt()
 weight=(1.+cfg.get('coordinate_tail_strength',0.)*(distance.detach()/6.).square()).clamp(max=4.)
 return (weight*distance).mean()

class Gallery:
 def __init__(self,city,device,data_dir=None):
  g=torch.load((Path(data_dir) if data_dir is not None else O/'data')/(city+'_gallery.pt'),map_location='cpu');self.features=g['features'].to(device).float();self.xy=g['xy'].to(device).float();self.cpu=g['xy'].numpy();self.minimum=self.cpu.min(0);self.stride=4.5
  self.xaxis=np.unique(self.cpu[:,0]);self.yaxis=np.unique(self.cpu[:,1]);ix=np.searchsorted(self.xaxis,self.cpu[:,0]);iy=np.searchsorted(self.yaxis,self.cpu[:,1]);grid=np.full((len(self.yaxis),len(self.xaxis)),-1,dtype=np.int64);grid[iy,ix]=np.arange(len(self.cpu));assert (grid>=0).all() and len(np.unique(grid))==len(self.cpu)
  self.grid_cpu=grid;self.grid=torch.tensor(grid,device=device);self.lookup={(int(x),int(y)):int(i) for i,(x,y) in enumerate(zip(ix,iy))};assert len(self.lookup)==len(self.cpu);self.allowed={};self.embedding=None;self.valid_windows={}
 def corridor(self,route,radius):
  name=route.get('geometry_key',route['name'])
  if name not in self.allowed:
   p=route.get('path_reference_points',route['waypoints']).to(self.xy);a=p[:-1];d=p[1:]-a
   # Vertex distance is an upper bound on distance to the polyline.
   # Only accept safely-inside vertices; all other points use exact segment distances.
   from scipy.spatial import cKDTree
   vertex_distance=cKDTree(p.detach().cpu().numpy()).query(self.cpu)[0]
   known=vertex_distance < max(0.,radius-.001);result=torch.as_tensor(known,device=self.xy.device,dtype=torch.bool);unknown=np.flatnonzero(~known)
   for off in range(0,len(unknown),512):
    ids=torch.as_tensor(unknown[off:off+512],device=self.xy.device);query=self.xy[ids];minimum=torch.full((len(ids),),float('inf'),device=self.xy.device)
    for begin in range(0,len(a),256):
     aa=a[begin:begin+256];dd=d[begin:begin+256];rel=query[:,None]-aa;frac=(rel*dd).sum(-1)/dd.square().sum(-1).clamp_min(1e-8);foot=aa+frac.clamp(0,1)[...,None]*dd;minimum=torch.minimum(minimum,(query[:,None]-foot).norm(dim=-1).amin(-1))
    result[ids]=minimum<=radius
   self.allowed[name]=result
  return self.allowed[name]
 def indices(self,center,n,allowed=None):
  # Actual ordinal axes preserve the half-stride edge rows/columns. No metric rounding.
  p=center.detach().cpu().numpy().reshape(2);ix=int(np.argmin(abs(self.xaxis-p[0])));iy=int(np.argmin(abs(self.yaxis-p[1])));x0=int(np.clip(ix-n//2,0,len(self.xaxis)-n));y0=int(np.clip(iy-n//2,0,len(self.yaxis)-n));result=self.grid[y0:y0+n,x0:x0+n].reshape(-1)
  if allowed is not None and not bool(allowed[result].all()):
   key=(id(allowed),n)
   if key not in self.valid_windows:
    mask=allowed.detach().cpu().numpy()[self.grid_cpu].astype(np.int64);prefix=np.pad(mask.cumsum(0).cumsum(1),((1,0),(1,0)));sums=prefix[n:,n:]-prefix[:-n,n:]-prefix[n:,:-n]+prefix[:-n,:-n];yy,xx=np.where(sums==n*n)
    if not len(xx):raise RuntimeError('Supplied route corridor has no complete %sx%s gallery window'%(n,n))
    ids=self.grid_cpu[yy+n//2,xx+n//2];self.valid_windows[key]=(yy,xx,self.xy[torch.as_tensor(ids,device=self.xy.device)])
   yy,xx,centers=self.valid_windows[key];j=int((centers-center.detach().reshape(1,2)).square().sum(-1).argmin());x0=int(xx[j]);y0=int(yy[j]);result=self.grid[y0:y0+n,x0:x0+n].reshape(-1)
  assert result.numel()==n*n
  return result
 def forward18(self,center,heading,allowed,stride=1):
  assert stride in [1,2,3]
  size=getattr(self,'initial_grid',6);direction=torch.stack([heading.cos(),heading.sin()]);mode=getattr(self,'first_lattice_centering','legacy')
  if mode=='legacy':window=self.indices(center,size*stride,allowed)
  else:
   n=size*stride;p=center.detach().cpu().numpy().astype(np.float64).reshape(2)
   if mode=='heading_tie':p=p+1e-6*direction.detach().cpu().numpy()
   cx=(self.xaxis[:1-n]+self.xaxis[n-1:])/2;cy=(self.yaxis[:1-n]+self.yaxis[n-1:])/2;x0=int(np.argmin(abs(cx-p[0])));y0=int(np.argmin(abs(cy-p[1])));window=self.grid[y0:y0+n,x0:x0+n].reshape(-1)
   if allowed is not None and not bool(allowed[window].all()):
    key=(id(allowed),n,'geometric')
    if key not in self.valid_windows:
     mask=allowed.detach().cpu().numpy()[self.grid_cpu].astype(np.int64);prefix=np.pad(mask.cumsum(0).cumsum(1),((1,0),(1,0)));sums=prefix[n:,n:]-prefix[:-n,n:]-prefix[n:,:-n]+prefix[:-n,:-n];yy,xx=np.where(sums==n*n)
     if not len(xx):raise RuntimeError('No complete geometric first lattice in supplied corridor')
     mid=np.stack([cx[xx],cy[yy]],axis=1);self.valid_windows[key]=(yy,xx,mid)
    yy,xx,mid=self.valid_windows[key];j=int(((mid-p)**2).sum(-1).argmin());x0=int(xx[j]);y0=int(yy[j]);window=self.grid[y0:y0+n,x0:x0+n].reshape(-1)
  ix=window.reshape(size*stride,size*stride)[::stride,::stride].reshape(-1);assert len(ix)==size*size;along=((self.xy[ix]-center.reshape(1,2))*direction).sum(-1);return ix[along.topk(size*size//2).indices]
 def embed(self,visual):
  with torch.no_grad():self.embedding=torch.cat([visual.encode_sat(self.features[i:i+2048]) for i in range(0,len(self.xy),2048)])

def prepare_route_geometry(waypoints):
 a=waypoints[:-1];d=waypoints[1:]-a;length=d.norm(dim=-1);cumulative=torch.cat([length.new_zeros(1),length.cumsum(0)]);return a,d,length,cumulative

def route_heading(position,waypoints,lookahead=0.,geometry=None):
 p=position.detach();a,d,length,cumulative=prepare_route_geometry(waypoints) if geometry is None else geometry;t=((p-a)*d).sum(-1)/d.square().sum(-1).clamp_min(1e-8);foot=a+t.clamp(0,1)[:,None]*d;i=(foot-p).square().sum(-1).argmin();v=d[i]
 if lookahead>0:
  # Supplied planned geometry only; no current or future observation GT.
  s=cumulative[i]+t[i].clamp(0,1)*length[i];target_s=(s+lookahead).clamp(max=cumulative[-1]);j=torch.searchsorted(cumulative[1:],target_s).clamp(max=len(length)-1);target=waypoints[j]+(target_s-cumulative[j])/length[j].clamp_min(1e-8)*d[j];delta=target-p
  if float(delta.norm())>1e-5:v=delta
 return torch.atan2(v[1],v[0])

def motion_step(motion,angle):
 m=motion.reshape(4);v=m[0]+m[2];acc=m[1]+m[3];direction=torch.stack([angle.cos(),angle.sin()]);return (v+.5*acc)*direction,(v+acc)*direction

def rollout(memory,visual,gallery,route,cfg,device,optimizer=None,limit=None):
 bench=cfg.get('_benchmark')
 if bench is not None:bench.route_enter(route)
 gallery.first_lattice_centering=cfg.get('first_lattice_centering','legacy');gallery.initial_grid=cfg.get('initial_grid',6)
 training=optimizer is not None;joint_visual=training and cfg.get('joint_visual_training',False);teacher=getattr(memory,'_retention_teacher',None) if training else None;teacher_hidden=None;teacher_losses=[];weight_penalties=[];memory.train(training);visual.eval();features=route['features'].to(device).float();points=route['waypoints'].to(device).float();start=route['known_start'].to(device).float();allowed=gallery.corridor(route,cfg['corridor_m']);kalman=CovarianceKalman(device,cfg['qscale']);speed=cfg['initial_speed'];guide=(OrderedReference(points,cfg.get('route_lookahead_m',0.),mode=cfg.get('route_heading_mode','lookahead')) if cfg.get('route_progress_tracking',False) else lambda p:route_heading(p,points,cfg.get('route_lookahead_m',0.)));heading=guide(start);initial_v=speed*torch.stack([heading.cos(),heading.sin()]);state=torch.cat([start,initial_v]);P=torch.diag(start.new_tensor([16.,9.,16.,16.]));hidden=None;previous5=start.new_tensor([[speed,0.,0.,0.,0.]]);previous_refined=start;previous_motion=previous5[0,:4];previous_heading=head_angle=start.new_tensor(0.);u1=u2=None;rows=[];losses=[];components=[];chunk_steps=[];chunk_actual=[];noise_events=0;chunk=None;calibration_chunk=None;kinematic_chunk=None;count=0;capture_count=0;active_counts=dict(GRU=0,Kalman=0,FinalMS=0);N=min(len(features),limit) if limit else len(features)
 # Train-only metric-origin augmentation, not a position/state reset.
 origin_offset=torch.randn(1,2,device=device)*cfg.get('coordinate_origin_sigma_m',0.) if training and cfg.get('coordinate_origin_sigma_m',0.)>0 else start.new_zeros(1,2)
 if training:optimizer.zero_grad(set_to_none=True)
 train_reanchors=0
 for i in range(N):
  if bench is not None:
   bench.begin(i);features[i]=bench.encode_query(i) if bench.mode!="features" else features[i];bench.mark("query_backbone")
  if cfg.get("hidden_reset_interval",0) and i and i%cfg["hidden_reset_interval"]==0:hidden=None
  if cfg.get("measure_time",False):
   import time
   torch.cuda.synchronize();frame_started=time.perf_counter()
   if "_raw_images" in route:features[i]=cfg["_backbone"](route["_raw_images"][i:i+1])[0]
  # Train-only rollout curriculum; no mid-route hidden/P/previous5 reset.
  # Complete Test always has optimizer=None, so this branch cannot run there.
  reanchor_interval=cfg.get('train_reanchor_interval',0)
  if training and reanchor_interval>0 and i>0 and i%reanchor_interval==0:
   anchor=route['gt_xy'][i-1].to(device).detach();state=torch.cat([anchor,state[2:].detach()]);previous_refined=anchor
   if cfg.get('route_progress_tracking',False):
    cursor=int(torch.searchsorted(route['train_waypoint_frame_indices'],torch.tensor(i-1),right=True))-1;guide.cursor=max(0,min(cursor,len(guide.d)-1))
   train_reanchors+=1
  reference_mode=cfg.get('reference_position_mode','final_MS')
  if cfg.get('route_progress_tracking',False):guide.advance(state[:2] if reference_mode in ['posterior_cursor','posterior_all'] else previous_refined,i)
  if training and i and i%cfg['tbptt']==0 and cfg.get('belief_sigma_m',0)>0 and float(torch.rand((),device=device))<.5:
   noise=torch.randn(2,device=device)*cfg['belief_sigma_m'];state=torch.cat([state[:2]+noise,state[2:]]);previous_refined=previous_refined+noise;P=P+torch.diag(start.new_tensor([cfg['belief_sigma_m']**2,cfg['belief_sigma_m']**2,0.,0.]));noise_events+=1
  if i:
   angle=guide(state[:2] if reference_mode=='posterior_all' else previous_refined)+previous_heading;step,velocity=motion_step(previous_motion,angle);pred,priorP=kalman.predict(state,P,step,velocity) if cfg.get('use_kalman',True) else (torch.cat([state[:2]+step,velocity]),P);search=previous_refined
  else:pred,priorP=state,P;search=start
  if bench is not None:bench.mark('reference_and_motion_prior')
  heading=guide(state[:2] if reference_mode=='posterior_all' else search)+previous_heading;ix=gallery.forward18(search,heading,allowed);centers=gallery.xy[ix]-start
  u=visual.encode_uav(features[i:i+1]);zsat=visual.encode_sat(gallery.features[ix]) if joint_visual else gallery.embedding[ix];scores=(u*zsat).sum(-1)/cfg.get('temperature',1.);prob=scores.softmax(-1);visual_xy=mean_shift(centers[None],prob[None],(search-start)[None],cfg['bandwidth'],cfg.get('initial_ms_iterations',3));context=(prob[:,None]*zsat).sum(0,keepdim=True)
  if bench is not None:bench.mark('initial_neighborhood_matching_MS')
  if u1 is None:u1=u2=u
  target=None
  if teacher is not None:
   with torch.no_grad():target=teacher(u.detach(),u1.detach(),u2.detach(),context.detach(),(visual_xy+origin_offset).detach(),previous5.detach(),teacher_hidden);teacher_hidden=target['hidden']
  use_gru=cfg.get('use_gru',True);use_kalman=cfg.get('use_kalman',True);use_refine=cfg.get('use_refine',True)
  if use_gru:out=memory(u,u1,u2,context,visual_xy+origin_offset,previous5,hidden)
  else:
   motion=visual_xy.new_tensor([[speed,0.,0.,0.]]);heading0=visual_xy.new_zeros(1,1)
   out=dict(measurement=visual_xy+origin_offset,variance=visual_xy.new_full((1,2),16.),hidden=visual_xy.new_zeros(1,256),motion=motion,heading=heading0,previous5=torch.cat([motion,heading0],-1),correction=visual_xy.new_zeros(1,2))
  out['variance']=out['variance']*out['variance'].new_tensor(cfg.get('variance_scale',1.));measurement=out['measurement'][0]+start-origin_offset[0]
  if bench is not None:bench.mark('GRU_and_heads')
  kalman.fixed_position_gain=cfg.get('fixed_position_gain')
  if use_kalman:post,cov,gain=kalman.update(pred,priorP,measurement,out['variance'][0])
  else:post=torch.cat([measurement,pred[2:]]);cov=priorP;gain=pred.new_zeros(4,2)
  if bench is not None:bench.mark('Kalman_update')
  center_mode=cfg.get('final_search_center','kalman');final_center=post[:2] if center_mode=='kalman' else (visual_xy[0]+start if center_mode=='visual_anchor' else .5*(visual_xy[0]+start+post[:2]))
  if cfg.get('measure_time',False):torch.cuda.synchronize();refine_started=time.perf_counter()
  if use_refine:
   fi=gallery.indices(final_center,cfg.get('final_grid',5),allowed);final_centers=gallery.xy[fi]-start
   if bench is not None:bench.mark('final_neighborhood')
   final_embedding=visual.encode_sat(gallery.features[fi]) if joint_visual else gallery.embedding[fi];final_scores=(u*final_embedding).sum(-1)/cfg.get('final_temperature',cfg.get('temperature',1.));fprob=final_scores.softmax(-1)
   if bench is not None:bench.mark('final_rescoring')
   decoder=cfg.get('final_decoder','mean_shift')
   if decoder=='argmax':refined=final_centers[fprob.argmax()]+start
   elif decoder=='weighted_average':refined=(fprob[:,None]*final_centers).sum(0)+start
   else:refined=mean_shift(final_centers[None],fprob[None],(post[:2]-start)[None],cfg.get('final_bandwidth',cfg['bandwidth']),cfg.get('final_ms_iterations',3))[0]+start
   if bench is not None:bench.mark('second_MS_or_decoder')
  else:fi=ix;final_centers=centers;refined=post[:2]
  if cfg.get('measure_time',False):torch.cuda.synchronize();refine_ms=(time.perf_counter()-refine_started)*1000

  if training:
   gt=route['gt_xy'][i].to(device);capture=bool(((gt-start)>=centers.amin(0)-gallery.stride/2).all() and ((gt-start)<=centers.amax(0)+gallery.stride/2).all());box_capture=capture
   if cfg.get('exact_candidate_support',False):
    positive_ix=gallery.indices(gt,1)[0];capture=bool((ix==positive_ix).any())
    if not hasattr(memory,'_support_audit'):memory._support_audit=dict(Train_N=0,bbox_positive_N=0,exact_positive_N=0,bbox_false_positive_N=0,unsupported_target_squared_sum=0.,total_target_squared_sum=0.,label_used_only_for_Train_loss=True,Test_forward_unchanged=True)
    sa=memory._support_audit;sa['Train_N']+=1;sa['bbox_positive_N']+=int(box_capture);sa['exact_positive_N']+=int(capture);sa['bbox_false_positive_N']+=int(box_capture and not capture);ds=float((gt-(visual_xy[0]+start)).square().sum().detach());sa['total_target_squared_sum']+=ds;sa['unsupported_target_squared_sum']+=ds*int(not capture)
   capture_count+=int(capture);res=measurement-gt;position=coordinate_loss(measurement,gt,cfg);nll=.5*(res.square()/out['variance'][0]+out['variance'][0].log()).mean();nll_is_supervised=bool(capture) or cfg.get('uncensored_nll',False);loss=position*float(capture)+cfg['nll_weight']*nll*float(nll_is_supervised)+cfg.get('first_MS_direct_weight',0.)*coordinate_loss(visual_xy[0]+start,gt,cfg)*float(capture);recovery_loss=position*float(not capture);loss=loss+cfg.get('measurement_recovery_weight',0.)*recovery_loss;posterior_loss=coordinate_loss(post[:2],gt,cfg);posterior_cov=cov[:2,:2]+torch.eye(2,device=device)*1e-5;chol=torch.linalg.cholesky(posterior_cov);post_res=(post[:2]-gt).reshape(2,1);posterior_nll=.5*((post_res.T@torch.cholesky_solve(post_res,chol)).squeeze()+2*chol.diag().log().sum());final_capture=bool(((gt-start)>=final_centers.amin(0)).all() and ((gt-start)<=final_centers.amax(0)).all());final_capture=bool((fi==positive_ix).any()) if cfg.get('exact_candidate_support',False) else final_capture;final_loss=coordinate_loss(refined,gt,cfg);loss=loss+cfg.get('posterior_nll_weight',0.)*posterior_nll+cfg['posterior_loss_weight']*posterior_loss*(float(capture) if cfg.get('exact_candidate_support',False) else 1.)+cfg['final_ms_loss_weight']*final_loss*(float(final_capture) if cfg.get('mask_final_support',False) else 1.);motion_loss=loss.new_zeros(());heading_loss=loss.new_zeros(());direct_motion_loss=loss.new_zeros(());head_errors=loss.new_zeros(6)
   if cfg.get('aux_positive_ce_weight',0)>0:
    # Training target only. Never add this target crop to the18/25 matching windows or Test.
    positive_ix=gallery.indices(gt,1)[0];positive=visual.encode_sat(gallery.features[positive_ix:positive_ix+1]);ce_terms=[]
    for current_ix,logits,temp in [(ix,scores,cfg.get('temperature',1.)),(fi,final_scores,cfg.get('final_temperature',cfg.get('temperature',1.)))]:
     present=(current_ix==positive_ix);has=bool(present.any());ce_target=present.float().argmax() if has else current_ix.new_tensor(len(current_ix));pos_score=(u*positive).sum()/temp;augmented=torch.cat([logits,pos_score.reshape(1).masked_fill(pos_score.new_tensor(has,dtype=torch.bool),-1e4)]);ce_terms.append(F.cross_entropy(augmented[None],ce_target.reshape(1)))
     if cfg.get('spatial_auxiliary',False):
      # Train GT supervises a spatial distribution. Inference receives only original18/25 candidates.
      label_xy=torch.cat([gallery.xy[current_ix],gallery.xy[positive_ix.reshape(1)]],0)
      label_logits=-(label_xy-gt).square().sum(-1)/(2*cfg['spatial_target_sigma_m']**2)
      if has:label_logits[-1]=-1e4
      labels=label_logits.softmax(-1).detach()
      ce_terms[-1]=-(labels*augmented.log_softmax(-1)).sum()
      if not hasattr(memory,'_spatial_target_audit'):memory._spatial_target_audit=dict(Train_terms=0,sum_max_target_probability=0.,min_target_entropy=1e9,sigma_m=cfg['spatial_target_sigma_m'],Train_only=True,Test_GT_used=False,inference_unchanged=True)
      ta=memory._spatial_target_audit;ta['Train_terms']+=1;ta['sum_max_target_probability']+=float(labels.max());ta['min_target_entropy']=min(ta['min_target_entropy'],float(-(labels*labels.clamp_min(1e-30).log()).sum()))
    loss=loss+cfg['aux_positive_ce_weight']*torch.stack(ce_terms).mean()
   if joint_visual and cfg.get('local_rank_weight',0)>0:
    # Train-only labels determine a mining pool, not the18/25 inference candidates.
    pool=gallery.indices(gt,9);distance=(gallery.xy[pool]-gt).norm(dim=-1);eligible=(distance>=6.75)&(distance<=27.)
    if bool(eligible.any()):
     with torch.no_grad():
      pool_embedding=visual.encode_sat(gallery.features[pool]);mining_score=(u.detach()*pool_embedding).sum(-1)/cfg.get('temperature',1.);hard_ix=pool[mining_score.masked_fill(~eligible,-1e9).argmax()]
     pos_ix=gallery.indices(gt,1)[0];positive_embedding=visual.encode_sat(gallery.features[pos_ix.reshape(1)]);negative_embedding=visual.encode_sat(gallery.features[hard_ix.reshape(1)]);gap=((u*positive_embedding).sum()-(u*negative_embedding).sum())/cfg.get('temperature',1.);rank_loss=F.relu(cfg['local_rank_margin']-gap);loss=loss+cfg['local_rank_weight']*rank_loss
     if not hasattr(memory,'_local_rank_audit'):memory._local_rank_audit=dict(Train_N=0,active_hinge_N=0,wrong_outranks_positive_N=0,rank_loss_sum=0.,gap_sum=0.,Train_only=True,Test_mining=False,inference_candidates_unchanged=True)
     ra=memory._local_rank_audit;ra['Train_N']+=1;ra['active_hinge_N']+=int(float(rank_loss.detach())>0);ra['wrong_outranks_positive_N']+=int(float(gap.detach())<0);ra['rank_loss_sum']+=float(rank_loss.detach());ra['gap_sum']+=float(gap.detach())
   kinematic_term=loss.new_zeros(())
   if i+1<N:
    actual=route['gt_xy'][i+1].to(device)-gt;kinematic_weight=actual.new_ones(())
    if cfg.get('temporal_turn_sigma_deg',0)>0 and i:
     prev_actual=gt-route['gt_xy'][i-1].to(device);cosine=(actual*prev_actual).sum()/(actual.norm()*prev_actual.norm()).clamp_min(1e-6);turn=torch.acos(cosine.clamp(-1,1));sigma=cfg['temporal_turn_sigma_deg']*math.pi/180.;kinematic_weight=.25+.75*torch.exp(-.5*(turn/sigma).square())
    next_reference=(guide.peek_heading(post[:2] if reference_mode=='posterior_all' else refined,i+1,advance_position=post[:2] if reference_mode in ['posterior_cursor','posterior_all'] else None) if cfg.get('align_next_reference',False) and cfg.get('route_progress_tracking',False) else guide(refined));nextangle=next_reference+out['heading'][0,0];step_next,_=motion_step(out['motion'],nextangle);loss=loss+kinematic_weight*F.smooth_l1_loss(step_next,actual);chunk_steps.append(step_next);chunk_actual.append(actual)
    # Kinematic labels are Train supervision only, not prediction inputs.
    target_angle=torch.atan2(actual[1],actual[0])-next_reference;heading_loss=(1.-torch.cos(out['heading'][0,0]-target_angle))*(nonstationary_heading_weight(actual) if cfg.get('explicit_head_supervision',False) else 1.);target_speed=actual.norm();mraw=out['motion'][0];motion_loss=F.smooth_l1_loss(mraw[0]+mraw[2]+.5*(mraw[1]+mraw[3]),target_speed);loss=loss+kinematic_weight*(cfg['heading_loss_weight']*heading_loss+cfg['motion_head_loss_weight']*motion_loss)
    # Identifiable effective v/a supervision: v+.5a equals the next observed displacement magnitude.
    previous_speed=(gt-route['gt_xy'][i-1].to(device)).norm() if i else target_speed.detach();effective_v=.5*(previous_speed+target_speed);effective_a=target_speed-previous_speed;va_loss=F.smooth_l1_loss(torch.stack([mraw[0]+mraw[2],mraw[1]+mraw[3]]),torch.stack([effective_v,effective_a]));loss=loss+kinematic_weight*cfg.get('motion_components_weight',0.)*va_loss
    if cfg.get('explicit_head_supervision',False):
     prior_displacement=(gt-route['gt_xy'][i-1].to(device)) if i else actual
     earlier_displacement=(route['gt_xy'][i-1].to(device)-route['gt_xy'][i-2].to(device)) if i>=2 else None
     component_targets,effective_targets=motion_component_targets(prior_displacement,actual,earlier_displacement,initial_speed=cfg['initial_speed'] if i==0 else None)
     direct_motion_loss=F.smooth_l1_loss(mraw,component_targets)
     loss=loss+cfg['identifiable_motion_weight']*direct_motion_loss
     effective_pred=torch.stack([mraw[0]+mraw[2],mraw[1]+mraw[3]])
     head_errors=torch.cat([(effective_pred-effective_targets).abs(),(mraw-component_targets).abs()])
     if not hasattr(memory,'_head_target_audit'):memory._head_target_audit=dict(targeted_Train_steps=0,stationary_heading_masked_N=0,first_examples=[],units='v and delta_v: m/nominal_step; a and delta_a: m/nominal_step^2; heading radians; dt=1 observation',no_inference_label_access=True,targets_independent_of_model_predictions=True)
     audit=memory._head_target_audit;audit['targeted_Train_steps']+=1;audit['stationary_heading_masked_N']+=int(float(actual.norm())<=1e-6)
     if len(audit['first_examples'])<12:audit['first_examples'].append(dict(motion_pred=mraw.detach().cpu().tolist(),motion_target=component_targets.cpu().tolist(),effective_v_a_target=effective_targets.cpu().tolist(),next_step_m=float(actual.norm()),heading_target_radians=float(target_angle.detach())))
    if cfg.get('align_next_reference',False):
     difference=torch.atan2(torch.sin(next_reference-guide(refined)),torch.cos(next_reference-guide(refined))).abs()
     if not hasattr(memory,'_next_reference_audit'):memory._next_reference_audit=dict(Train_steps=0,changed_N=0,sum_angle_difference_deg=0.,max_angle_difference_deg=0.,same_next_reference_for_displacement_and_heading_targets=True,Test_forward_unchanged=True)
     ra=memory._next_reference_audit;degrees=float(difference)*180/math.pi;ra['Train_steps']+=1;ra['changed_N']+=int(degrees>1e-4);ra['sum_angle_difference_deg']+=degrees;ra['max_angle_difference_deg']=max(ra['max_angle_difference_deg'],degrees)
    kinematic_term=kinematic_weight*(F.smooth_l1_loss(step_next,actual)+cfg['heading_loss_weight']*heading_loss+cfg['motion_head_loss_weight']*motion_loss+cfg.get('motion_components_weight',0.)*va_loss)+cfg.get('identifiable_motion_weight',0.)*direct_motion_loss
    kinematic_chunk=kinematic_term if kinematic_chunk is None else kinematic_chunk+kinematic_term
   if cfg.get('paper_temporal_objective',False):
    displacement=F.smooth_l1_loss(step_next,actual) if i+1<N else position.new_zeros(())
    loss=float(capture)*(position+.05*nll)+displacement
   if target is not None:
    consistency=F.smooth_l1_loss(out['correction'],target['correction'])+F.smooth_l1_loss(out['variance'].log(),target['variance'].log())+F.smooth_l1_loss(out['motion'],target['motion'])+(1.-torch.cos(out['heading']-target['heading'])).mean()
    loss=loss+cfg['teacher_retention_weight']*consistency;teacher_losses.append(float(consistency.detach()))
   calibration_nll=.5*(res.detach().square()/out['variance'][0]+out['variance'][0].log()).mean()*cfg['nll_weight'];calibration_nll=calibration_nll*(float(capture) if cfg.get('exact_candidate_support',False) else 1.);calibration_chunk=calibration_nll if calibration_chunk is None else calibration_chunk+calibration_nll
   components.append(dict(posterior=float(posterior_loss.detach()),final_MS=float(final_loss.detach()),capture=int(capture),nll_supervised=int(nll_is_supervised),variance_mean=float(out['variance'][0].detach().mean()),recovery=float(recovery_loss.detach()),final_capture=int(final_capture),heading=float(heading_loss.detach()),motion=float(motion_loss.detach()),motion_components_direct=float(direct_motion_loss.detach()),effective_speed_abs_error=float(head_errors[0].detach()),effective_acceleration_abs_error=float(head_errors[1].detach()),motion_base_velocity_error=float(head_errors[2].detach()),motion_base_acceleration_error=float(head_errors[3].detach()),motion_residual_velocity_error=float(head_errors[4].detach()),motion_residual_acceleration_error=float(head_errors[5].detach())))
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite temporal loss '+route['name'])
   chunk=loss if chunk is None else chunk+loss;count+=1;losses.append(float(loss.detach()))
  elif bench is None:
   expected=np.full(2,np.nan);predicted=refined.detach().cpu().numpy();rows.append(dict(route=route['name'],frame_id=int(route['frame_ids'][i]),search_center_x=float(search[0]),search_center_y=float(search[1]),pred_x=float(predicted[0]),pred_y=float(predicted[1]),gt_x=float(expected[0]),gt_y=float(expected[1]),error_m=float(np.linalg.norm(predicted-expected)),first_ms_x=float(visual_xy[0,0]+start[0]),first_ms_y=float(visual_xy[0,1]+start[1]),measurement_x=float(measurement[0]),measurement_y=float(measurement[1]),kalman_x=float(post[0]),kalman_y=float(post[1]),final_center_x=float(final_center[0]),final_center_y=float(final_center[1]),variance_x=float(out['variance'][0,0]),variance_y=float(out['variance'][0,1]),gain_norm=float(gain.norm()),first_candidate_ids=ix.detach().cpu().tolist() if cfg.get('record_candidate_ids',False) else [],final_candidate_ids=fi.detach().cpu().tolist() if cfg.get('record_candidate_ids',False) else [],first_candidate_count=int(ix.numel()),variance_source='GRU_variance_head_positive_global_calibration',previous_feedback_dim=int(previous5.shape[-1]),reference_segment_cursor=int(guide.cursor) if cfg.get('route_progress_tracking',False) else -1,motion_base_v=float(out['motion'][0,0]),motion_base_a=float(out['motion'][0,1]),motion_delta_v=float(out['motion'][0,2]),motion_delta_a=float(out['motion'][0,3]),heading_relative_rad=float(out['heading'][0,0]),reference_heading_rad=float(guide(refined)),inertial_prior_x=float(pred[0]),inertial_prior_y=float(pred[1]),correction_norm=float(out['correction'].norm()),final_ms_shift_m=float((refined-post[:2]).norm()),final_grid=cfg.get('final_grid',5),final_regular_5x5=bool(torch.unique(gallery.xy[fi][:,0]).numel()==5 and torch.unique(gallery.xy[fi][:,1]).numel()==5)))
  if bench is None:
   active_counts['GRU']+=int(float(out['correction'].detach().norm())>1e-9);active_counts['Kalman']+=int(float(gain.detach().norm())>1e-9);active_counts['FinalMS']+=int(float((refined-post[:2]).detach().norm())>1e-9)
  if cfg.get('measure_time',False):
   torch.cuda.synchronize();rows[-1]['IT_ms']=(time.perf_counter()-frame_started)*1000;rows[-1]['final_IT_ms']=refine_ms
  state,P,hidden,previous5=post,cov,out['hidden'],out['previous5'];previous_motion=out['motion'][0];previous_heading=out['heading'][0,0];previous_refined=refined;u2,u1=u1,u
  if bench is not None:rows.append(bench.end(i,refined))
  if training and (count==cfg['tbptt'] or i+1==N):
   block=F.smooth_l1_loss(torch.stack(chunk_steps).mean(0),torch.stack(chunk_actual).mean(0)) if chunk_steps else chunk.new_zeros(());penalty=chunk.new_zeros(())
   if cfg.get('weight_retention',0)>0:
    source=memory._retention_source;penalty=sum((p-source[n]).square().sum() for n,p in memory.named_parameters())*cfg['weight_retention'];weight_penalties.append(float(penalty.detach()))
   variance_params=list(memory.variance.parameters());calibration_grads=None
   if cfg.get('variance_gradient_mode')=='nll_only':
    calibration_grads=torch.autograd.grad(calibration_chunk/count,variance_params,retain_graph=True);assert all(torch.isfinite(g).all() for g in calibration_grads)
   motion_params=list(memory.motion.parameters())+list(memory.heading.parameters())
   if kinematic_chunk is not None:
    kin_objective=kinematic_chunk/count+cfg['block_mean_weight']*block
    raw_kin_grads=torch.autograd.grad(kin_objective,motion_params,retain_graph=True,allow_unused=True)
    kin_grads=[torch.zeros_like(p) if g is None else g for p,g in zip(motion_params,raw_kin_grads)]
   else:kin_grads=[torch.zeros_like(p) for p in motion_params]
   assert all(torch.isfinite(g).all() for g in kin_grads)
   (chunk/count+cfg['block_mean_weight']*block+penalty).backward()
   total_grads=[torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in motion_params]
   total_flat=torch.cat([g.flatten() for g in total_grads]);kin_flat=torch.cat([g.flatten() for g in kin_grads]);norms=float(total_flat.norm()),float(kin_flat.norm())
   cosine=float(torch.dot(total_flat,kin_flat)/(total_flat.norm()*kin_flat.norm()).clamp_min(1e-12)) if min(norms)>0 else None
   if not hasattr(memory,'_kinematic_gradient_audit'):memory._kinematic_gradient_audit=dict(blocks=0,conflicting_blocks=0,supervised_blocks=0,first_blocks=[],mode=cfg.get('kinematic_gradient_mode','audit_only'),inference_forward_unchanged=True)
   ka=memory._kinematic_gradient_audit;ka['blocks']+=1;ka['supervised_blocks']+=int(norms[1]>0);ka['conflicting_blocks']+=int(cosine is not None and cosine<0)
   if len(ka['first_blocks'])<40:ka['first_blocks'].append(dict(total_head_gradient_norm=norms[0],supervised_head_gradient_norm=norms[1],gradient_cosine=cosine,chunk_length=count))
   if cfg.get('kinematic_gradient_mode')=='conflict_projection':
    # Preserve kinematic supervision and remove only the opposing component
    # of the remaining localization gradient, jointly across both heads.
    residual=total_flat-kin_flat
    dot=torch.dot(residual,kin_flat);denom=kin_flat.square().sum()
    conflict=bool(dot<0 and denom>1e-20)
    projected=residual-dot/denom.clamp_min(1e-20)*kin_flat if conflict else residual
    assigned=kin_flat+projected
    assert torch.isfinite(assigned).all()
    if conflict:
     assert float(torch.dot(projected,kin_flat))>=-1e-5*max(float(projected.norm()*kin_flat.norm()),1.)
    offset=0
    for p in motion_params:
     p.grad=assigned[offset:offset+p.numel()].view_as(p).detach().clone();offset+=p.numel()
    assert offset==assigned.numel()
    ka['projected_blocks']=ka.get('projected_blocks',0)+int(conflict)
    ka['retained_localization_gradient_blocks']=ka.get('retained_localization_gradient_blocks',0)+int(float(projected.norm())>0)
   if cfg.get('kinematic_gradient_mode')=='kinematic_only':
    for p,g in zip(motion_params,kin_grads):p.grad=g.detach().clone()
    assert all(torch.equal(p.grad,g) for p,g in zip(motion_params,kin_grads))

   if calibration_grads is not None:
    total_norm=float(torch.stack([p.grad.norm() for p in variance_params]).norm());cal_norm=float(torch.stack([g.norm() for g in calibration_grads]).norm())
    for p,g in zip(variance_params,calibration_grads):p.grad=g.detach().clone()
    assert all(torch.equal(p.grad,g) for p,g in zip(variance_params,calibration_grads))
    if not hasattr(memory,'_variance_gradient_audit'):memory._variance_gradient_audit=dict(blocks=0,first_blocks=[],variance_gradient_source='uncensored Gaussian NLL, detached measurement residual; other parameter gradients unchanged',inference_unchanged=True)
    audit=memory._variance_gradient_audit;audit['blocks']+=1
    if len(audit['first_blocks'])<10:audit['first_blocks'].append(dict(all_loss_gradient_norm=total_norm,assigned_calibration_gradient_norm=cal_norm))
   clip_groups=[group['params'] for group in optimizer.param_groups] if cfg.get('gradient_clip_mode','global')=='per_group' else [[p for group in optimizer.param_groups for p in group['params']]]
   norms=[float(torch.nn.utils.clip_grad_norm_(params,cfg.get('gradient_clip',5.))) for params in clip_groups]
   if not hasattr(memory,'_clip_audit'):memory._clip_audit=dict(mode=cfg.get('gradient_clip_mode','global'),blocks=0,clipped_group_counts=[0]*len(norms),first_blocks=[])
   ca=memory._clip_audit;ca['blocks']+=1;ca['clipped_group_counts']=[a+int(b>cfg.get('gradient_clip',5.)) for a,b in zip(ca['clipped_group_counts'],norms)]
   if len(ca['first_blocks'])<40:ca['first_blocks'].append(norms)
   optimizer.step();optimizer.zero_grad(set_to_none=True);state=state.detach();P=P.detach();hidden=hidden.detach();previous5=previous5.detach();previous_motion=previous_motion.detach();previous_heading=previous_heading.detach();previous_refined=previous_refined.detach();u1=u1.detach();u2=u2.detach();chunk=None;calibration_chunk=None;kinematic_chunk=None;count=0;chunk_steps=[];chunk_actual=[]
 return dict(train_reanchors=train_reanchors,teacher_consistency_loss=float(np.mean(teacher_losses)) if teacher_losses else 0.,weight_retention_penalty=float(np.mean(weight_penalties)) if weight_penalties else 0.,rows=rows,loss=float(np.mean(losses)) if losses else None,N=N,capture_count=capture_count,active_counts=active_counts,noise_events=noise_events,loss_components={k:float(np.mean([z[k] for z in components])) for k in ['posterior','final_MS','heading','motion','capture','final_capture','nll_supervised','variance_mean','recovery','motion_components_direct','effective_speed_abs_error','effective_acceleration_abs_error','motion_base_velocity_error','motion_base_acceleration_error','motion_residual_velocity_error','motion_residual_acceleration_error']} if components else {})

def visual_epoch(visual,gallery,routes,optimizer,cfg,device,seed):
 visual.train();tasks=[(r,i) for r in routes for i in range(len(r['features']))];rng=np.random.RandomState(seed);rng.shuffle(tasks);totals=[]
 for off in range(0,len(tasks),cfg['visual_batch']):
  batch=tasks[off:off+cfg['visual_batch']];uf=[];indices=[];gts=[]
  for route,i in batch:
   # Supervised Train-only candidate construction, never used by inference.
   gt=route['gt_xy'][i].to(device);jitter=torch.tensor(rng.uniform(-8,8,size=2),device=device,dtype=torch.float32);ix=gallery.forward18(gt+jitter,route_heading(gt+jitter,route['waypoints'].to(device).float()),gallery.corridor(route,cfg['corridor_m']));uf.append(route['features'][i]);indices.append(ix);gts.append(gt)
  ix=torch.stack(indices);centers=gallery.xy[ix];gt=torch.stack(gts);zu=visual.encode_uav(torch.stack(uf).to(device).float());sf=gallery.features[ix];zs=visual.encode_sat(sf.reshape(-1,576)).reshape(len(batch),18,512);scores=(zu[:,None]*zs).sum(-1);target=(centers-gt[:,None]).square().sum(-1).argmin(-1);prob=scores.softmax(-1);weighted=(prob[:,:,None]*centers).sum(1);loss=F.cross_entropy(scores,target,label_smoothing=.05)+F.smooth_l1_loss(weighted,gt);optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(visual.parameters(),5.);optimizer.step();totals.append(float(loss.detach()))
 return float(np.mean(totals))
