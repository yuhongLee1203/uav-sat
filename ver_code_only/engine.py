from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import mean_shift,CovarianceKalman
O=Path(__file__).resolve().parent

class Gallery:
 def __init__(self,city,device,data_dir=None):
  g=torch.load(Path(data_dir or O/'data')/(city+'_gallery.pt'),map_location='cpu');self.features=g['features'].to(device).float();self.xy=g['xy'].to(device).float();self.cpu=g['xy'].numpy();self.minimum=self.cpu.min(0);self.stride=float(g.get('stride_m',4.5))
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
 def forward18(self,center,heading,allowed):
  ix=self.indices(center,6,allowed);assert len(ix)==36;direction=torch.stack([heading.cos(),heading.sin()]);along=((self.xy[ix]-center.reshape(1,2))*direction).sum(-1);return ix[along.topk(18).indices]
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
 training=optimizer is not None;memory.train(training);visual.eval();features=route['features'].to(device).float();points=route['waypoints'].to(device).float();start=route['known_start'].to(device).float();allowed=gallery.corridor(route,cfg['corridor_m']);kalman=CovarianceKalman(device,cfg['qscale']);speed=cfg['initial_speed'];guide=lambda p:route_heading(p,points,cfg.get('route_lookahead_m',0.));heading=guide(start);initial_v=speed*torch.stack([heading.cos(),heading.sin()]);state=torch.cat([start,initial_v]);P=torch.diag(start.new_tensor([16.,9.,16.,16.]));hidden=None;previous5=start.new_tensor([[speed,0.,0.,0.,0.]]);previous_refined=start;previous_motion=previous5[0,:4];previous_heading=start.new_tensor(0.);u1=u2=None;rows=[];losses=[];components=[];chunk_steps=[];chunk_actual=[];chunk=None;count=0;capture_count=0;active_counts=dict(GRU=0,Kalman=0,FinalMS=0);N=min(len(features),limit) if limit else len(features)
 if training:optimizer.zero_grad(set_to_none=True)
 for i in range(N):
  if i:
   angle=guide(previous_refined)+previous_heading;step,velocity=motion_step(previous_motion,angle);pred,priorP=kalman.predict(state,P,step,velocity);search=previous_refined
  else:pred,priorP=state,P;search=start
  heading=guide(search)+previous_heading;ix=gallery.forward18(search,heading,allowed);centers=gallery.xy[ix]-start
  u=visual.encode_uav(features[i:i+1]);zsat=gallery.embedding[ix];scores=(u*zsat).sum(-1)/cfg.get('temperature',1.);prob=scores.softmax(-1);visual_xy=mean_shift(centers[None],prob[None],(search-start)[None],cfg['bandwidth'],3);context=(prob[:,None]*zsat).sum(0,keepdim=True)
  if u1 is None:u1=u2=u
  out=memory(u,u1,u2,context,visual_xy,previous5,hidden);out['variance']=out['variance']*out['variance'].new_tensor(cfg.get('variance_scale',1.));measurement=out['measurement'][0]+start;post,cov,gain=kalman.update(pred,priorP,measurement,out['variance'][0]);fi=gallery.indices(post[:2],5,allowed);final_centers=gallery.xy[fi]-start;final_embedding=gallery.embedding[fi];final_scores=(u*final_embedding).sum(-1)/cfg.get('final_temperature',cfg.get('temperature',1.));fprob=final_scores.softmax(-1);refined=mean_shift(final_centers[None],fprob[None],(post[:2]-start)[None],cfg.get('final_bandwidth',cfg['bandwidth']),3)[0]+start
  if training:
   gt=route['gt_xy'][i].to(device);capture=bool(((gt-start)>=centers.amin(0)-gallery.stride/2).all() and ((gt-start)<=centers.amax(0)+gallery.stride/2).all());capture_count+=int(capture);res=measurement-gt;position=F.smooth_l1_loss(measurement,gt);nll=.5*(res.square()/out['variance'][0]+out['variance'][0].log()).mean();nll_is_supervised=True;loss=position*float(capture)+cfg['nll_weight']*nll*float(nll_is_supervised);posterior_loss=F.smooth_l1_loss(post[:2],gt);final_capture=bool(((gt-start)>=final_centers.amin(0)).all() and ((gt-start)<=final_centers.amax(0)).all());final_loss=F.smooth_l1_loss(refined,gt);loss=loss+cfg['posterior_loss_weight']*posterior_loss+cfg['final_ms_loss_weight']*final_loss*float(final_capture);motion_loss=loss.new_zeros(());heading_loss=loss.new_zeros(())
   if i+1<N:
    actual=route['gt_xy'][i+1].to(device)-gt;kinematic_weight=actual.new_ones(())
    nextangle=guide(refined)+out['heading'][0,0];step_next,_=motion_step(out['motion'],nextangle);loss=loss+kinematic_weight*F.smooth_l1_loss(step_next,actual);chunk_steps.append(step_next);chunk_actual.append(actual)
    # Kinematic labels are Train supervision only, not prediction inputs.
    target_angle=torch.atan2(actual[1],actual[0])-guide(refined);heading_loss=1.-torch.cos(out['heading'][0,0]-target_angle);target_speed=actual.norm();mraw=out['motion'][0];motion_loss=F.smooth_l1_loss(mraw[0]+mraw[2]+.5*(mraw[1]+mraw[3]),target_speed);loss=loss+kinematic_weight*(cfg['heading_loss_weight']*heading_loss+cfg['motion_head_loss_weight']*motion_loss)
   components.append(dict(posterior=float(posterior_loss.detach()),final_MS=float(final_loss.detach()),capture=int(capture),nll_supervised=int(nll_is_supervised),variance_mean=float(out['variance'][0].detach().mean()),final_capture=int(final_capture),heading=float(heading_loss.detach()),motion=float(motion_loss.detach())))
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite temporal loss '+route['name'])
   chunk=loss if chunk is None else chunk+loss;count+=1;losses.append(float(loss.detach()))
  else:
   expected=np.full(2,np.nan);predicted=refined.detach().cpu().numpy();rows.append(dict(route=route['name'],frame_id=int(route['frame_ids'][i]),search_center_x=float(search[0]),search_center_y=float(search[1]),pred_x=float(predicted[0]),pred_y=float(predicted[1]),gt_x=float(expected[0]),gt_y=float(expected[1]),error_m=float(np.linalg.norm(predicted-expected)),first_ms_x=float(visual_xy[0,0]+start[0]),first_ms_y=float(visual_xy[0,1]+start[1]),measurement_x=float(measurement[0]),measurement_y=float(measurement[1]),kalman_x=float(post[0]),kalman_y=float(post[1]),final_center_x=float(post[0]),final_center_y=float(post[1]),variance_x=float(out['variance'][0,0]),variance_y=float(out['variance'][0,1]),gain_norm=float(gain.norm()),first_candidate_count=int(ix.numel()),variance_source='GRU_variance_head_positive_global_calibration',previous_feedback_dim=int(previous5.shape[-1]),correction_norm=float(out['correction'].norm()),final_ms_shift_m=float((refined-post[:2]).norm()),final_grid=5,final_regular_5x5=bool(torch.unique(gallery.xy[fi][:,0]).numel()==5 and torch.unique(gallery.xy[fi][:,1]).numel()==5)))
  active_counts['GRU']+=int(float(out['correction'].detach().norm())>1e-9);active_counts['Kalman']+=int(float(gain.detach().norm())>1e-9);active_counts['FinalMS']+=int(float((refined-post[:2]).detach().norm())>1e-9)
  state,P,hidden,previous5=post,cov,out['hidden'],out['previous5'];previous_motion=out['motion'][0];previous_heading=out['heading'][0,0];previous_refined=refined;u2,u1=u1,u
  if training and (count==cfg['tbptt'] or i+1==N):
   block=F.smooth_l1_loss(torch.stack(chunk_steps).mean(0),torch.stack(chunk_actual).mean(0)) if chunk_steps else chunk.new_zeros(())
   (chunk/count+cfg['block_mean_weight']*block).backward()
   torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],cfg.get('gradient_clip',5.));optimizer.step();optimizer.zero_grad(set_to_none=True);state=state.detach();P=P.detach();hidden=hidden.detach();previous5=previous5.detach();previous_motion=previous_motion.detach();previous_heading=previous_heading.detach();previous_refined=previous_refined.detach();u1=u1.detach();u2=u2.detach();chunk=None;count=0;chunk_steps=[];chunk_actual=[]
 return dict(rows=rows,loss=float(np.mean(losses)) if losses else None,N=N,capture_count=capture_count,active_counts=active_counts,loss_components={k:float(np.mean([z[k] for z in components])) for k in ['posterior','final_MS','heading','motion','capture','final_capture','nll_supervised','variance_mean']} if components else {})
