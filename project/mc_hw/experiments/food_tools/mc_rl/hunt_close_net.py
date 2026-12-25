"""Short RGB sequence predicts approach / stop-and-aim / attack. No privileged input."""
import torch
from torch import nn
class CloseNet(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.GroupNorm(6,24),nn.SiLU(),nn.Conv2d(24,32,3,2,1),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(432,64),nn.SiLU());self.memory=nn.GRU(68,64,batch_first=True);self.head=nn.Linear(64,3)
 def forward(self,images,scalars):
  b,t,h,w,c=images.shape;x=self.encoder(images.reshape(-1,h,w,c).permute(0,3,1,2).float()/255.).reshape(b,t,64);y,_=self.memory(torch.cat([x,scalars.float()],-1));return self.head(y[:,-1])
def action_label(distance,ray_in_reach,ray_visible=True):
 if ray_in_reach:return 2
 return 0 if distance>2.8 and ray_visible else 1
