"""ROCKET-1-inspired RGB+mask policy; local CPU tracker, not SAM-2."""
from collections import deque
import cv2,numpy as np,torch
from torch import nn
from mc_rl.hunting import HuntNet,HuntingAgent,load_hunting_agent,ACTIONS
from mc_rl.features import pov_array,vectorize
from mc_rl.tasks import TASK_INDEX
MASK_ACTIONS=ACTIONS+('aim_left','aim_right','aim_up','aim_down','tree_step','noop')

def segment_region(image,center=(.5,.5),radius=10):
 """Weak foreground segmentation from a prompted ROI; not a ground-truth mask."""
 image=np.ascontiguousarray(image,dtype=np.uint8);h,w=image.shape[:2];x,y=int(center[0]*w),int(center[1]*h)
 x0,y0=max(1,x-radius),max(1,y-radius);x1,y1=min(w-1,x+radius),min(h-1,y+radius)
 out=np.zeros((h,w),np.uint8)
 if x1-x0<3 or y1-y0<3:return out
 labels=np.zeros((h,w),np.uint8);labels[y0:y1,x0:x1]=cv2.GC_PR_FGD
 labels[max(y0,y-2):min(y1,y+3),max(x0,x-2):min(x1,x+3)]=cv2.GC_FGD
 # Do not prompt/track the fixed crosshair.
 labels[h//2-1:h//2+2,w//2-1:w//2+2]=cv2.GC_PR_BGD
 try:cv2.grabCut(image,labels,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
 except cv2.error:return out
 out[((labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD))]=1
 return out

class RegionTracker:
 def __init__(self):self.reset()
 def reset(self):self.image=None;self.mask=None;self.points=None;self.confidence=0.;self.reason='inactive';self.last_tick=-1
 def arm(self,image,tick,center=(.5,.5)):
  mask=segment_region(image,center);self.reset()
  if mask.sum()<8:self.reason='segmentation_failed';return False
  self.image=np.asarray(image).copy();self.mask=mask;self.last_tick=tick;self.confidence=1.;self.reason='prompted_region';self._points();return self.points is not None
 def _points(self):
  mask=(self.mask*255).astype(np.uint8);mask[29:36,29:36]=0
  self.points=cv2.goodFeaturesToTrack(cv2.cvtColor(self.image,cv2.COLOR_RGB2GRAY),maxCorners=40,qualityLevel=.01,minDistance=2,mask=mask)
 def update(self,image,tick):
  if self.image is None or self.points is None:return np.zeros((64,64),np.uint8)
  if tick-self.last_tick>80:self.reset();self.reason='stale';return np.zeros((64,64),np.uint8)
  before=cv2.cvtColor(self.image,cv2.COLOR_RGB2GRAY);after=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
  forward,status,_=cv2.calcOpticalFlowPyrLK(before,after,self.points,None,winSize=(15,15),maxLevel=2)
  if forward is None:self.reset();self.reason='flow_failed';return np.zeros((64,64),np.uint8)
  backward,back_status,_=cv2.calcOpticalFlowPyrLK(after,before,forward,None,winSize=(15,15),maxLevel=2)
  if backward is None:self.reset();self.reason='flow_failed';return np.zeros((64,64),np.uint8)
  good=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(backward[:,0]-self.points[:,0],axis=1)<1.5)
  if good.sum()<3:self.reset();self.reason='insufficient_consistent_points';return np.zeros((64,64),np.uint8)
  old=self.points[good,0];new=forward[good,0];matrix,inliers=cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=2.)
  if matrix is None or inliers is None or inliers.mean()<.6:self.reset();self.reason='inconsistent_motion';return np.zeros((64,64),np.uint8)
  scale=float(np.linalg.norm(matrix[0,:2]))
  if not .65<scale<1.5:self.reset();self.reason='implausible_scale';return np.zeros((64,64),np.uint8)
  warped=cv2.warpAffine(self.mask,matrix,(64,64),flags=cv2.INTER_NEAREST)
  if warped.sum()<8:self.reset();self.reason='outside_image';return np.zeros((64,64),np.uint8)
  self.image=np.asarray(image).copy();self.mask=warped;self.last_tick=tick;self.confidence=float(good.mean()*inliers.mean());self.reason='flow_tracked';self._points();return warped.copy()

class MaskHuntNet(nn.Module):
 def __init__(self,config):
  super().__init__();self.base=HuntNet(**config);self.config=config;self.base.rgb.net[0]=nn.Conv2d(4,32,8,stride=4);self.action=nn.Linear(config.get('hidden',128),len(MASK_ACTIONS))
 def initialize(self,baseline):
  state={k:v.clone() for k,v in baseline['state_dict'].items()};old=state['rgb.net.0.weight'];state['rgb.net.0.weight']=torch.cat((old,torch.zeros_like(old[:,:1])),1);self.base.load_state_dict(state)
  with torch.no_grad():
   self.action.weight.zero_();self.action.bias.fill_(-2);self.action.weight[:len(ACTIONS)].copy_(self.base.action.weight);self.action.bias[:len(ACTIONS)].copy_(self.base.action.bias)
 def forward(self,pov,mask,vec):
  b,t=pov.shape[:2];rgbm=torch.cat((pov,mask[...,None].to(pov.dtype)*255),-1)
  if self.base.vec_mask is not None:vec=vec*torch.as_tensor(self.base.vec_mask,device=vec.device)
  features=torch.cat((self.base.rgb(rgbm.reshape(-1,64,64,4)),self.base.vec(vec.reshape(b*t,-1))),-1).reshape(b,t,-1);h,_=self.base.memory(features);return self.action(h[:,-1])

class MaskHuntingAgent(HuntingAgent):
 def reset(self):super().reset();self.region=RegionTracker();self.mask_history=deque(maxlen=8);self.mask_diagnostic={};self.mask_last_meat=None
 def _food_action(self,observation,state,allowed):
  image=pov_array(observation)
  if self.mask_last_meat is not None and state['meat']>self.mask_last_meat:self.region.reset();self.mask_history.clear()
  self.mask_last_meat=state['meat'];mask=self.region.update(image,self.mem.ticks)
  if mask.sum()<8 or self.region.confidence<.6:
   self.mask_history.clear();action=super()._food_action(observation,state,allowed)
   if action=='attack':self.region.arm(image,self.mem.ticks)
   self.mask_diagnostic=dict(stage='baseline_acquisition',mask_area=int(mask.sum()),tracker=self.region.reason)
   return action
  vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec);self.mask_history.append((image,mask,vec));history=list(self.mask_history)
  while len(history)<8:history.insert(0,history[0])
  frames,masks,vectors=map(np.stack,zip(*history))
  ready_frames=list(self.hunt_frames);ready_vectors=list(self.hunt_vectors)
  while len(ready_frames)<8:ready_frames.insert(0,ready_frames[0]);ready_vectors.insert(0,ready_vectors[0])
  with torch.no_grad():
   logits=self.mask_net(torch.as_tensor(frames[None],device=self.device),torch.as_tensor(masks[None],device=self.device),torch.as_tensor(vectors[None],device=self.device));ready=float(self.hunt_ready_net(torch.as_tensor(np.stack(ready_frames)[None],device=self.device),torch.as_tensor(np.stack(ready_vectors)[None],device=self.device))[2].sigmoid().item())
  scores=logits[0].cpu().numpy();ys,xs=np.nonzero(mask);centered=abs(float(xs.mean())-32)<8 and abs(float(ys.mean())-32)<8
  if ready<self.hunt_threshold or not centered:scores[MASK_ACTIONS.index('attack')]=-1e9
  action=MASK_ACTIONS[int(scores.argmax())]
  if action in ('forward','forward_jump','back'):action=self._movement_safety(action,observation,state)
  elif action=='tree_step':
   safe=self._movement_safety('forward',observation,state);action='tree_step' if safe=='forward' else safe
  self.hunt_stage='attack' if action=='attack' else 'approach';self.mask_diagnostic=dict(stage='rgb_mask_policy',mask_area=int(mask.sum()),confidence=self.region.confidence,ready=ready,tracker=self.region.reason);return action

def load_mask_agent(checkpoint,wood,device='cpu'):
 data=torch.load(checkpoint,map_location=device);agent=load_hunting_agent(data['baseline_checkpoint'],wood,device);agent.__class__=MaskHuntingAgent;agent.reset();agent.mask_net=MaskHuntNet(data['config']).to(device).eval();agent.mask_net.load_state_dict(data['state_dict']);return agent
