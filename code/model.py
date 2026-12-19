"""Independent implementation of submitted TriScope Eqs.(1)-(5)."""
import torch
from torch import nn
import torch.nn.functional as F

class VisualHeads(nn.Module):
 def __init__(self):
  super().__init__();self.uav=nn.Sequential(nn.Linear(576,512),nn.GELU(),nn.Linear(512,512));self.satellite=nn.Sequential(nn.Linear(576,512),nn.GELU(),nn.Linear(512,512))
 def encode_uav(self,x):return F.normalize(self.uav(x.float()),dim=-1)
 def encode_sat(self,x):return F.normalize(self.satellite(x.float()),dim=-1)

class PaperMemory(nn.Module):
 def __init__(self,initial_speed=5.):
  super().__init__()
  def projector(n):return nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.LayerNorm(128))
  self.projectors=nn.ModuleList([projector(512) for _ in range(3)]+[nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.LayerNorm(128)) for n in [512,2,5]])
  self.gru=nn.GRUCell(768,256)
  def head(n):return nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,n))
  self.correction=head(2);self.variance=head(2);self.motion=head(4);self.heading=head(1)
  for h in [self.correction,self.motion,self.heading]:nn.init.normal_(h[-1].weight,std=.001);nn.init.zeros_(h[-1].bias)
  with torch.no_grad():self.motion[-1].bias[0]=initial_speed;self.variance[-1].bias.fill_(16.)
 def forward(self,u,u1,u2,sat_context,visual_xy,previous5,hidden):
  window=getattr(self,'frame_window',3)
  if window==1:u1=u2=u
  elif window==2:u2=u1
  inputs=[(u+u1+u2)/3,u-u1,u-2*u1+u2,sat_context,visual_xy,previous5]
  e=torch.cat([p(x) for p,x in zip(self.projectors,inputs)],dim=-1);h=self.gru(e,hidden)
  delta=self.correction(h);var=F.softplus(self.variance(h))+1e-5;motion=self.motion(h);heading=self.heading(h)
  return dict(hidden=h,measurement=visual_xy+delta,variance=var,motion=motion,heading=heading,previous5=torch.cat([motion,heading],dim=-1),correction=delta)

def mean_shift(centers,probability,seed,bandwidth=.5,iterations=3):
 # Single seed at the supplied center, Eq.(2); independent per-axis [-1,1].
 lo=centers.amin(dim=-2,keepdim=True);hi=centers.amax(dim=-2,keepdim=True);middle=(hi+lo)/2;scale=((hi-lo)/2).clamp_min(1e-5);coords=(centers-middle)/scale;point=(seed.unsqueeze(-2)-middle)/scale
 for _ in range(iterations):
  dist=(coords-point).square().sum(-1);logw=probability.clamp_min(1e-30).log()-dist/(2*bandwidth**2);w=logw.softmax(dim=-1);point=(w.unsqueeze(-1)*coords).sum(-2,keepdim=True)
 return (point*scale+middle).squeeze(-2)

class CovarianceKalman:
 def __init__(self,device,qscale=1.):
  self.F=torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.],[0.,0.,1.,0.],[0.,0.,0.,1.]],device=device)
  self.H=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]],device=device);self.Q=torch.diag(torch.tensor([10.,10.,1.,1.],device=device))*qscale;self.I=torch.eye(4,device=device)
 def predict(self,state,P,step,velocity):
  xi=torch.cat([state[:2]+step,velocity])-self.F@state
  return self.F@state+xi,self.F@P@self.F.T+self.Q
 def update(self,predicted,P,measurement,variance):
  R=torch.diag(variance);S=self.H@P@self.H.T+R;K=torch.linalg.solve(S,(P@self.H.T).T).T
  if getattr(self,'fixed_position_gain',None) is not None:K=K.clone();K[:2]=torch.eye(2,device=K.device)*self.fixed_position_gain
  post=predicted+K@(measurement-self.H@predicted);A=self.I-K@self.H;cov=A@P@A.T+K@R@K.T
  return post,(cov+cov.T)/2,K

class FrozenBackbone(nn.Module):
 def __init__(self, weights_path=None):
  from torchvision import models
  super().__init__();self.network=models.mobilenet_v3_small(weights=None)
  if weights_path is not None:
   state=torch.load(weights_path,map_location='cpu')
   if 'backbone' in state:state=state['backbone']
   if not any(k.startswith('classifier.') for k in state):self.network.classifier=nn.Identity()
   self.network.load_state_dict(state)
  self.network.classifier=nn.Identity()
  self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None]);self.requires_grad_(False);self.eval()
 @torch.no_grad()
 def forward(self,image):
  self.eval();image=F.interpolate(image.float(),size=(224,224),mode='bilinear',align_corners=False);return self.network((image-self.mean)/self.std)

class FieldAnchor(nn.Module):
 def __init__(self,initial_speed=5.,backbone_weights=None):
  super().__init__();self.backbone=FrozenBackbone(backbone_weights);self.visual=VisualHeads();self.memory=PaperMemory(initial_speed)
 def encode_uav_image(self,image):return self.visual.encode_uav(self.backbone(image))
 def encode_satellite_image(self,image):return self.visual.encode_sat(self.backbone(image))
