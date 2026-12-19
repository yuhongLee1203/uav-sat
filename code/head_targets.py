"""Fixed Train trajectory targets; nominal dt=1. Never use model predictions as labels."""
import torch

def motion_component_targets(previous_displacement,next_displacement,earlier_displacement=None,initial_speed=None):
 previous_speed=previous_displacement.detach().norm();next_speed=next_displacement.detach().norm()
 velocity=.5*(previous_speed+next_speed);acceleration=next_speed-previous_speed
 if initial_speed is not None:
  base_v=velocity.new_tensor(float(initial_speed));base_a=velocity.new_zeros(())
 else:
  earlier_speed=earlier_displacement.detach().norm() if earlier_displacement is not None else previous_speed
  base_a=previous_speed-earlier_speed;base_v=previous_speed+.5*base_a
 targets=torch.stack([base_v,base_a,velocity-base_v,acceleration-base_a]).detach()
 return targets,torch.stack([velocity,acceleration]).detach()

def nonstationary_heading_weight(displacement):return (displacement.detach().norm()>1e-6).to(displacement)
