"""RGB model with separate center-material and reach outputs.

The reach input can be restricted to a centered crop for a controlled
comparison. The full view remains available to replay the original run.
"""
import torch
from torch import nn
from torch.nn import functional as F

class SpatialWoodModel(nn.Module):
    def __init__(self, reach_view='full64'):
        super().__init__()
        if reach_view not in ('full64', 'center32'):
            raise ValueError(f'Unsupported reach input: {reach_view}')
        self.reach_view = reach_view
        self.local=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,1,1))
        self.context=nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(512,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,pov):
        x=pov.permute(0,3,1,2).float()/255
        heatmap=self.local(x)
        # At even image dimensions, continuous optical center lies between pixels.
        center=heatmap[:,:,31:33,31:33].mean((1,2,3))
        reach_input = x[:, :, 16:48, 16:48] if self.reach_view == 'center32' else x
        reach=self.context(reach_input).squeeze(-1)
        return dict(material_heatmap_logits=heatmap,center_log_logits=center,log_reachable_logits=reach,
                    joint_probability=center.sigmoid()*reach.sigmoid())

def masked_binary_loss(logits,targets):
    known=targets>=0
    if not known.any():return logits.sum()*0
    return F.binary_cross_entropy_with_logits(logits[known],targets[known].float())
