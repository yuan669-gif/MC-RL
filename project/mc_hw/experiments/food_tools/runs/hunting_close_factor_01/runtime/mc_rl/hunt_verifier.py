"""Second-stage RGB animal/background verifier for frozen detector proposals."""
import cv2,numpy as np,torch
from torch import nn

def candidate_crop(image,center):
 image=np.asarray(image,np.uint8);h,w=image.shape[:2];x=int(round(float(center[0])*w));y=int(round(float(center[1])*h));padded=cv2.copyMakeBorder(image,32,32,32,32,cv2.BORDER_REPLICATE);views=[]
 for radius in (8,16):
  patch=padded[y+32-radius:y+32+radius,x+32-radius:x+32+radius];views.append(cv2.resize(patch,(32,32),interpolation=cv2.INTER_LINEAR))
 return np.ascontiguousarray(np.concatenate(views,-1))

class CandidateVerifier(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(6,16,3,2,1),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.Conv2d(32,48,3,1,1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(48*16,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,image):return self.net(image.permute(0,3,1,2).float()/255.).squeeze(-1)

class VerifiedDetector:
 def __init__(self,base,verifier,threshold,device='cpu'):
  self.base=base;self.verifier=verifier;self.threshold=threshold;self.device=device;self.stats=dict(candidates=0,accepted=0,rejected=0)
 def locate(self,image,threshold,device='cpu'):
  with torch.no_grad():heat=self.base(torch.as_tensor(image[None],device=device)).sigmoid()[0].cpu().numpy()
  animal_threshold=threshold[0] if isinstance(threshold,(list,tuple)) else threshold;item_threshold=threshold[1] if isinstance(threshold,(list,tuple)) else threshold;candidates=[];scores=heat[0].copy()
  for i in range(3):
   y,x=np.unravel_index(scores.argmax(),scores.shape);score=float(scores[y,x])
   if score<animal_threshold:break
   candidates.append(dict(kind='animal',center=((x+.5)/16,(y+.5)/16),confidence=score));scores[max(0,y-2):y+3,max(0,x-2):x+3]=-1
  accepted=[]
  if candidates:
   crops=np.stack([candidate_crop(image,c['center']) for c in candidates])
   with torch.no_grad():prob=self.verifier(torch.as_tensor(crops,device=self.device)).sigmoid().cpu().numpy()
   for c,p in zip(candidates,prob):
    self.stats['candidates']+=1;c['verifier_probability']=float(p)
    if p>=self.threshold:self.stats['accepted']+=1;accepted.append(c)
    else:self.stats['rejected']+=1
  y,x=np.unravel_index(heat[1].argmax(),heat[1].shape)
  if heat[1,y,x]>=item_threshold:accepted.append(dict(kind='item',center=((x+.5)/16,(y+.5)/16),confidence=float(heat[1,y,x])))
  return sorted(accepted,key=lambda c:c['confidence']*c.get('verifier_probability',1.),reverse=True)
