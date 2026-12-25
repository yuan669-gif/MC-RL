"""Reference-conditioned BC inspired by ROCKET-2; own data and weights only."""
import math
from collections import deque
import numpy as np
import torch
from torch import nn
from mc_rl.hunting import HuntNet,HuntingAgent,load_hunting_agent,ACTIONS
from mc_rl.features import pov_array,vectorize
from mc_rl.tasks import TASK_INDEX
GOAL_ACTIONS=ACTIONS+('aim_left','aim_right','aim_up','aim_down','tree_step','noop')

def relative_pose(state,anchor,tick,anchor_tick):
 d=math.radians((state['yaw']-anchor['yaw']+180)%360-180)
 return np.asarray([math.sin(d),math.cos(d),(state['pitch']-anchor['pitch'])/90.,min(max(tick-anchor_tick,0),1000)/1000.],np.float32)
def center_mask():
 mask=np.zeros((64,64),np.float32);mask[24:40,24:40]=1.;return mask

def roi_mask(center):
 mask=np.zeros((64,64),np.float32);x,y=[int(round(v*64)) for v in center];mask[max(0,y-8):min(64,y+8),max(0,x-8):min(64,x+8)]=1.;return mask

class ReferenceHuntNet(nn.Module):
 def __init__(self,config):
  super().__init__();self.base=HuntNet(**config);self.config=config
  self.memory=nn.GRU(160+256+4+16,config.get('hidden',128),batch_first=True)
  self.previous=nn.Embedding(len(GOAL_ACTIONS)+1,16)
  self.action=nn.Linear(config.get('hidden',128),len(GOAL_ACTIONS));self.visible=nn.Linear(config.get('hidden',128),1);self.target=nn.Linear(config.get('hidden',128),64)
 def initialize(self,baseline):
  self.base.load_state_dict(baseline['state_dict'])
  with torch.no_grad():
   self.memory.weight_ih_l0.zero_();self.memory.weight_ih_l0[:,:160].copy_(self.base.memory.weight_ih_l0)
   self.memory.weight_hh_l0.copy_(self.base.memory.weight_hh_l0);self.memory.bias_ih_l0.copy_(self.base.memory.bias_ih_l0);self.memory.bias_hh_l0.copy_(self.base.memory.bias_hh_l0)
   self.action.weight.zero_();self.action.bias.fill_(-2.)
   self.action.weight[:len(ACTIONS)].copy_(self.base.action.weight);self.action.bias[:len(ACTIONS)].copy_(self.base.action.bias)
 def forward(self,pov,vec,goal,mask,pose,previous):
  b,t=pov.shape[:2]
  if self.base.vec_mask is not None:vec=vec*torch.tensor(self.base.vec_mask,device=vec.device)
  current=torch.cat((self.base.rgb(pov.reshape(-1,*pov.shape[2:])),self.base.vec(vec.reshape(b*t,-1))),-1).reshape(b,t,-1)
  masked=(goal.float()*mask[:,:,:,None]).to(torch.uint8)
  reference=torch.cat((self.base.rgb(goal),self.base.rgb(masked)),-1)[:,None].expand(-1,t,-1)
  h,_=self.memory(torch.cat((current,reference,pose.float(),self.previous(previous.long())),-1));h=h[:,-1]
  return self.action(h),self.visible(h).squeeze(-1),self.target(h)

class ReferenceHuntingAgent(HuntingAgent):
 def reset(self):
  super().reset();self.goal_image=None;self.goal_mask=None;self.goal_pose=None;self.goal_tick=0;self.goal_history=deque(maxlen=8);self.goal_previous=len(GOAL_ACTIONS);self.goal_last_meat=None;self.reference_diagnostic={}
 def _food_action(self,observation,state,allowed):
  if self.goal_last_meat is not None and state['meat']>self.goal_last_meat:
   self.goal_image=None;self.goal_history.clear()
  self.goal_last_meat=state['meat']
  if self.goal_image is not None and self.mem.ticks-self.goal_tick>=640:
   self.goal_image=None;self.goal_history.clear()
  if self.goal_image is None:
   action=super()._food_action(observation,state,allowed)
   if action=='attack':
    self.goal_image=pov_array(observation).copy();self.goal_mask=center_mask();self.goal_pose=dict(yaw=state['yaw'],pitch=state['pitch']);self.goal_tick=self.mem.ticks;self.goal_previous=GOAL_ACTIONS.index('attack');self.goal_history.clear()
   self.reference_diagnostic=dict(stage='baseline_acquisition',reference_active=self.goal_image is not None)
   return action
  image=pov_array(observation);vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec)
  self.goal_history.append((image,vec,relative_pose(state,self.goal_pose,self.mem.ticks,self.goal_tick),self.goal_previous))
  history=list(self.goal_history)
  while len(history)<8:history.insert(0,history[0])
  frames,vectors,poses,prev=map(np.stack,zip(*history))
  with torch.no_grad():
   logits,visible,target=self.reference_net(torch.tensor(frames[None],device=self.device),torch.tensor(vectors[None],device=self.device),torch.tensor(self.goal_image[None],device=self.device),torch.tensor(self.goal_mask[None],device=self.device),torch.tensor(poses[None],device=self.device),torch.tensor(prev[None],device=self.device))
   ready=float(self.hunt_ready_net(torch.tensor(frames[None],device=self.device),torch.tensor(vectors[None],device=self.device))[2].sigmoid().item())
  visibility=float(visible.sigmoid().item());scores=logits[0].cpu().numpy()
  if visibility<self.reference_visibility_threshold or ready<self.hunt_threshold:scores[GOAL_ACTIONS.index('attack')]=-1e9
  action=GOAL_ACTIONS[int(scores.argmax())]
  if visibility>=self.reference_visibility_threshold and ready>=self.hunt_threshold:action='attack'
  self.hunt_stage='attack' if action=='attack' else 'approach'
  if action in ('forward','forward_jump','back'):action=self._movement_safety(action,observation,state)
  elif action=='tree_step':
   safe=self._movement_safety('forward',observation,state);action='tree_step' if safe=='forward' else safe
  self.goal_previous=GOAL_ACTIONS.index(action) if action in GOAL_ACTIONS else len(GOAL_ACTIONS)
  self.reference_diagnostic=dict(stage='reference_policy',reference_active=True,visibility=visibility,ready=ready,reference_age=self.mem.ticks-self.goal_tick)
  return action

def load_reference_agent(checkpoint,wood,device='cpu'):
 data=torch.load(checkpoint,map_location=device);agent=load_hunting_agent(data['baseline_checkpoint'],wood,device);agent.__class__=ReferenceHuntingAgent;agent.reset()
 agent.reference_net=ReferenceHuntNet(data['config']).to(device).eval();agent.reference_net.load_state_dict(data['state_dict']);agent.reference_visibility_threshold=.6;return agent
