import copy
"""Ordered supplied-route traversal; consumes predicted position, never frame labels."""
import numpy as np
import torch
class OrderedReference:
 def __init__(self,waypoints,lookahead,mode="lookahead"):
  self.mode=mode
  self.points=waypoints.detach().cpu().numpy().astype(np.float64);self.a=self.points[:-1];self.d=np.diff(self.points,axis=0);self.length=np.linalg.norm(self.d,axis=1);self.arc=np.r_[0.,np.cumsum(self.length)];self.cursor=0;self.lookahead=float(lookahead);self.last_updated_step=-1;self.transitions=0
  assert len(self.d)>0 and np.isfinite(self.points).all()
 def project(self,p,i):
  t=float(np.dot(p-self.a[i],self.d[i])/max(float(self.length[i]**2),1e-12));foot=self.a[i]+np.clip(t,0.,1.)*self.d[i];return float(np.linalg.norm(foot-p)),t
 def advance_numpy(self,p,step):
  if step==self.last_updated_step:return
  assert step>self.last_updated_step;self.last_updated_step=step
  while self.cursor<len(self.d)-1:
   distance,t=self.project(p,self.cursor);next_distance,_=self.project(p,self.cursor+1)
   # Follow only successive connected segments. No global nearest-segment jump,
   # fixed per-frame travel bound, output clipping, label input, or state reset.
   reached=bool(t>=1.-1e-7 or np.linalg.norm(p-self.points[self.cursor+1])<=1e-5)
   if next_distance<distance-1e-7 or (reached and next_distance<=distance+1e-7):self.cursor+=1;self.transitions+=1
   else:break
 def advance(self,position,step):self.advance_numpy(position.detach().cpu().numpy().astype(np.float64),step)
 def heading_numpy(self,p):
  if self.mode in ['next_waypoint','segment_tangent']:
   v=(self.points[self.cursor+1]-p) if self.mode=='next_waypoint' else self.d[self.cursor].copy()
   if np.linalg.norm(v)<=1e-5:v=self.d[self.cursor]
   return float(np.arctan2(v[1],v[0]))
  _,t=self.project(p,self.cursor);progress=self.arc[self.cursor]+np.clip(t,0.,1.)*self.length[self.cursor];target=min(progress+self.lookahead,self.arc[-1]);j=min(int(np.searchsorted(self.arc[1:],target)),len(self.d)-1);q=self.points[j]+(target-self.arc[j])/max(self.length[j],1e-12)*self.d[j];v=q-p
  if np.linalg.norm(v)<=1e-5:v=self.d[self.cursor]
  return float(np.arctan2(v[1],v[0]))
 def __call__(self,position):return position.new_tensor(self.heading_numpy(position.detach().cpu().numpy().astype(np.float64)))

 def peek_heading(self,position,step,advance_position=None):
  # Same cursor update as next inference step, without mutating current state.
  other=copy.copy(self);other.advance(position if advance_position is None else advance_position,step);return other(position)
