"""RGB foreground detector trained on paired-render masks. No game privileged inputs."""
import numpy as np,torch
from torch import nn
from torch.nn import functional as F

class RenderGroundingNet(nn.Module):
    def __init__(self):
        super().__init__()
        def layer(a,b,stride=1,dilation=1):return [nn.Conv2d(a,b,3,stride,padding=dilation,dilation=dilation,bias=False),nn.GroupNorm(8,b),nn.SiLU()]
        self.encoder=nn.Sequential(*(layer(3,24,2)+layer(24,48)+layer(48,64,dilation=2)+layer(64,64,dilation=4)))
        self.heat=nn.Conv2d(64,1,1,bias=False)
        self.presence=nn.Linear(64,1);nn.init.constant_(self.presence.bias,-3.)
    def forward(self,images):
        x=images.permute(0,3,1,2).float()/255.
        features=self.encoder(x)
        return self.heat(features)[:,0],self.presence(features.mean((2,3)))[:,0],features.square().mean(1)
    @staticmethod
    def confidence(heat,presence,energy):
        score=heat.sigmoid()*presence.sigmoid()[:,None,None]
        return torch.where(energy>1e-8,score,torch.zeros_like(score))
    def scores(self,images):return self.confidence(*self(images))

def render_mask(before,animal,after):
    """Reject moving backgrounds; retain largest stable changed foreground component.
    Render differences may include animal shadows; caller records this limitation.
    """
    import cv2
    b=np.asarray(before,dtype=np.int16);a=np.asarray(animal,dtype=np.int16);c=np.asarray(after,dtype=np.int16)
    noise=np.max(abs(b-c),axis=2)
    change=np.minimum(np.max(abs(a-b),axis=2),np.max(abs(a-c),axis=2))
    raw=((change>=18)&(noise<=10)).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
    if count<=1:return None,dict(reason='no_stable_component')
    index=1+int(stats[1:,cv2.CC_STAT_AREA].argmax());x,y,w,h,area=map(int,stats[index])
    if area<8 or w<3 or h<3 or area>1400 or w>55 or h>55:return None,dict(reason='component_size',area=area,box=[x,y,x+w,y+h])
    # Include disconnected animal parts within an expanded component box.
    mask=np.zeros_like(raw);x1=max(0,x-2);y1=max(0,y-2);x2=min(64,x+w+2);y2=min(64,y+h+2);mask[y1:y2,x1:x2]=raw[y1:y2,x1:x2]
    ys,xs=np.nonzero(mask)
    if not len(xs):return None,dict(reason='empty')
    return mask,dict(area=int(mask.sum()),box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],background_changed_pixels=int((noise>10).sum()))
