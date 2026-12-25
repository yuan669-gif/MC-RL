"""Separate distance, alignment, and attackability from standard RGB sequences."""
import numpy as np,torch
from torch import nn
from mc_rl.hunt_close_net import CloseNet
class FactorNet(nn.Module):
 def __init__(self):
  super().__init__();base=CloseNet();self.encoder=base.encoder;self.memory=base.memory;self.range=nn.Linear(64,3);self.alignment=nn.Linear(64,2);self.attack=nn.Linear(64,2)
 def forward(self,images,scalars):
  b,t,h,w,c=images.shape;x=self.encoder(images.reshape(-1,h,w,c).permute(0,3,1,2).float()/255.).reshape(b,t,64);h,_=self.memory(torch.cat([x,scalars.float()],-1));h=h[:,-1];return dict(range=self.range(h),alignment=self.alignment(h),attack=self.attack(h))
def supervision(distance,ray_visible,ray_reachable,visual_match):
 label=0 if distance<1.4 else 1 if distance<=2.6 else 2
 known=bool(ray_visible and visual_match and (distance<=2.6 or distance>=3.2))
 return label,known,int(ray_visible),int(ray_reachable)
def rank_metrics(m):
 values=[m['range_min_recall']/.5,m['approach_recall']/.5,m['stop_recall']/.8,m['alignment_balanced_accuracy']/.7,m['attack_precision']/.9,m['attack_recall']/.5]
 support=min(m['range_support'])>=10 and m['attack_positive']>=20
 ok=bool(support and min(values)>=1.)
 return (int(ok),int(support),float(min(values)),float(np.mean(np.minimum(values,1.))),float(m['attack_precision']*m['attack_recall']))
