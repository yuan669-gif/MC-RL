"""Independent RGB grounding: no action, scalar, recurrent, or privileged inputs."""
import torch
from torch import nn

class GroundingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.ReLU(),nn.Conv2d(24,48,3,2,1),nn.ReLU(),nn.Conv2d(48,64,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(64,64,3,padding=4,dilation=4),nn.ReLU())
        self.heat=nn.Conv2d(64,1,1)
    def forward(self,images):
        if images.ndim!=4 or images.shape[1:]!=(64,64,3):raise ValueError('Expected N x 64 x 64 x 3 RGB')
        return self.heat(self.encoder(images.permute(0,3,1,2).float()/255.))[:,0]
