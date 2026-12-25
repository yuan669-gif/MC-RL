"""Frozen paired detector + small RGB-local animal verifier. CPU/RGB only."""
import cv2,numpy as np,torch
from torch import nn
from mc_rl.hunt_render_grounding import RenderGroundingNet

def local_crop(image,center):
    image=np.asarray(image,np.uint8);x=int(round(float(center[0])*64));y=int(round(float(center[1])*64));padded=cv2.copyMakeBorder(image,16,16,16,16,cv2.BORDER_REPLICATE);views=[]
    for radius in (4,10):
        patch=padded[y+16-radius:y+16+radius,x+16-radius:x+16+radius];views.append(cv2.resize(patch,(24,24),interpolation=cv2.INTER_LINEAR))
    return np.ascontiguousarray(np.concatenate(views,-1))

def proposals(heat,limit=8,minimum=.02):
    work=np.asarray(heat).copy();out=[]
    for _ in range(limit):
        y,x=np.unravel_index(work.argmax(),work.shape);score=float(work[y,x])
        if score<minimum:break
        out.append(dict(x=int(x),y=int(y),center=((x+.5)/32,(y+.5)/32),score=score));work[max(0,y-2):y+3,max(0,x-2):x+3]=-1.
    return out

class LocalVerifier(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(6,24,3,2,1,bias=False),nn.GroupNorm(6,24),nn.SiLU(),nn.Conv2d(24,32,3,2,1,bias=False),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,48,3,padding=1,bias=False),nn.GroupNorm(8,48),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(48*9,64),nn.SiLU(),nn.Linear(64,1));nn.init.constant_(self.net[-1].bias,-2.)
    def forward(self,crops):return self.net(crops.permute(0,3,1,2).float()/255.)[:,0]

class LocalGroundingScorer(nn.Module):
    def __init__(self,base,verifier):
        super().__init__();self.base=base;self.verifier=verifier
        for parameter in self.base.parameters():parameter.requires_grad_(False)
    def scores(self,images):
        with torch.no_grad():heat=self.base.scores(images).cpu().numpy()
        raw=images.cpu().numpy();rows=[];crops=[]
        for j,q in enumerate(heat):
            for candidate in proposals(q):rows.append((j,candidate));crops.append(local_crop(raw[j],candidate['center']))
        out=np.zeros_like(heat)
        if crops:
            with torch.no_grad():prob=self.verifier(torch.as_tensor(np.stack(crops))).sigmoid().cpu().numpy()
            for (j,c),v in zip(rows,prob):out[j,c['y'],c['x']]=c['score']*float(v)
        return torch.as_tensor(out)

def load_local_checkpoint(path):
    data=torch.load(path,map_location='cpu');base_data=torch.load(data['base_checkpoint'],map_location='cpu');base=RenderGroundingNet();base.load_state_dict(base_data['state_dict']);verifier=LocalVerifier();verifier.load_state_dict(data['verifier_state_dict']);return LocalGroundingScorer(base,verifier).eval(),data
