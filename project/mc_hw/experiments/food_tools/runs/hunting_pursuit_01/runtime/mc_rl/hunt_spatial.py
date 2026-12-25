"""Spatial RGB target localization; fifth-round readiness stays frozen."""
import math
from collections import deque
import numpy as np
import torch
from torch import nn
from mc_rl.hunting import HuntingAgent,load_hunting_agent
from mc_rl.features import pov_array,vectorize
from mc_rl.tasks import TASK_INDEX

class SpatialHuntNet(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.ReLU(),nn.Conv2d(24,48,3,2,1),nn.ReLU(),nn.Conv2d(48,64,3,1,1),nn.ReLU())
  self.heat=nn.Conv2d(64,1,1);self.presence=nn.Linear(64,1);self.range=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1));self.kind=nn.Linear(64,2)
 def forward(self,pov):
  x=pov.permute(0,3,1,2).float()/255.;h=self.encoder(x);heat=self.heat(h).flatten(1);attention=heat.softmax(-1);pooled=h.mean((2,3));local=(h.flatten(2)*attention[:,None]).sum(-1)
  return dict(heat=heat,present=self.presence(pooled).squeeze(-1),log_distance=self.range(torch.cat((pooled,local),-1)).squeeze(-1),kind=self.kind(local))

def projection(entity,state):
 # Training labels only, in unobstructed diagnostic arenas. 130-degree square camera (local MineRL options fov=1.5).
 height=.65 if entity['name']=='Cow' else .4 if entity['name']=='Pig' else .1
 dx,dz=entity['dx'],entity['dz'];vertical=entity['dy']+height-1.62;yaw=math.radians(state['yaw']);pitch=math.radians(state['pitch'])
 right=-dx*math.cos(yaw)-dz*math.sin(yaw);forward=-dx*math.sin(yaw)+dz*math.cos(yaw)
 up=vertical*math.cos(pitch)+forward*math.sin(pitch);depth=forward*math.cos(pitch)-vertical*math.sin(pitch)
 if depth<=.1:return None
 scale=2*math.tan(math.radians(65))*depth
 return .5+right/scale,.5-up/scale,math.hypot(dx,dz)

def spatial_action(center,distance,ready,kind='animal'):
 x,y=center
 if x<.47:return 'aim_left'
 if x>.53:return 'aim_right'
 if y<.46:return 'aim_up'
 if y>.54:return 'aim_down'
 if kind=='animal' and distance<=2.8 and ready:return 'attack'
 if kind=='item' or distance>2.2:return 'tree_step'
 return 'noop' # Do not keep walking through a close animal or invent an attack.

class SpatialHuntingAgent(HuntingAgent):
 def reset(self):
  super().reset();self.spatial_misses=0;self.spatial_seen=False;self.spatial_scan=0;self.spatial_last_aim=None;self.spatial_last_attack=-1000;self.spatial_last_seen=-1000;self.spatial_diagnostic={}
 def choose(self,observation,state):
  # During hunting, allow the camera to follow low targets without the old 35-degree reset.
  if self.phase=='food' and self.food_start is not None:
   self._observe_safety(state)
   if state['air']<290:return self._recover_water(state)
   if state['meat']>=2 or state['life']<12 or self.mem.ticks>=10000 or self.mem.ticks-self.food_start>=3000:
    self.food_finished=True;self.phase='survival'
   else:
    if state['wooden_sword']>=1 and state['hand']!='wooden_sword':return 'equip_sword'
    return self._food_action(observation,state,set())
  return super().choose(observation,state)
 def _food_action(self,observation,state,allowed):
  image=pov_array(observation);vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec)
  frames=list(self.hunt_frames);vectors=list(self.hunt_vectors)
  while len(frames)<8:frames.insert(0,frames[0]);vectors.insert(0,vectors[0])
  with torch.no_grad():
   output=self.spatial_net(torch.as_tensor(image[None],device=self.device))
   ready=float(self.hunt_ready_net(torch.as_tensor(np.stack(frames)[None],device=self.device),torch.as_tensor(np.stack(vectors)[None],device=self.device))[2].sigmoid().item())
  confidence=float(output['present'].sigmoid().item());attention=output['heat'][0].softmax(-1);grid=torch.tensor([[(i%16+.5)/16,(i//16+.5)/16] for i in range(256)],device=self.device);center=(attention[:,None]*grid).sum(0);x,y=map(float,center);distance=float(output['log_distance'].clamp(-2,4).exp().item());kind='animal' if int(output['kind'].argmax(-1))==0 else 'item'
  self.hunt_ready_probability=ready
  self.spatial_diagnostic=dict(confidence=confidence,x=x,y=y,distance=distance,kind=kind)
  if confidence>=self.spatial_threshold:
   self.spatial_misses=0;self.spatial_seen=True;self.spatial_last_seen=self.mem.ticks;self.spatial_last_aim=(state['yaw']+math.degrees(math.atan((x-.5)*2*math.tan(math.radians(65)))),float(np.clip(state['pitch']+math.degrees(math.atan((y-.5)*2*math.tan(math.radians(65)))),-45,75)))
   self.hunt_stage='pickup' if kind=='item' else 'approach'
   action=spatial_action((x,y),distance,ready>=self.hunt_threshold and self.mem.ticks-self.spatial_last_attack>=16,kind)
   if action=='attack':self.hunt_stage='attack';self.spatial_last_attack=self.mem.ticks
  else:
   self.spatial_misses+=1;self.hunt_stage='search'
   if self.spatial_last_aim is not None and self.mem.ticks-self.spatial_last_seen<=160:
    yaw,pitch=self.spatial_last_aim;delta=(yaw-state['yaw']+180)%360-180
    sweep=(0,15,-15,30,-30)[min(4,(self.mem.ticks-self.spatial_last_seen)//32)];delta+=sweep
    action='aim_right' if delta>4 else 'aim_left' if delta<-4 else 'aim_down' if state['pitch']<pitch-5 else 'aim_up' if state['pitch']>pitch+5 else 'turn_right'
   else:
    self.spatial_scan+=1;action='look_level' if abs(state['pitch'])>25 else 'turn_right'
    if not self.spatial_seen and self.spatial_scan%25==0:action='tree_step'
  if action=='tree_step':
   safe=self._movement_safety('forward',observation,state);action='tree_step' if safe=='forward' else safe
  self.hunt_proposal=action;self.hunt_safety_override=False
  return action

class SpatialHuntingAgentV2(SpatialHuntingAgent):
 def reset(self):
  super().reset()
  from mc_rl.hunt_pursuit import PursuitController
  self.pursuit=PursuitController()
 def _food_action(self,observation,state,allowed):
  image=pov_array(observation);vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec)
  frames=list(self.hunt_frames);vectors=list(self.hunt_vectors)
  while len(frames)<8:frames.insert(0,frames[0]);vectors.insert(0,vectors[0])
  with torch.no_grad():
   output=self.spatial_net(torch.as_tensor(image[None],device=self.device));ready=float(self.hunt_ready_net(torch.as_tensor(np.stack(frames)[None],device=self.device),torch.as_tensor(np.stack(vectors)[None],device=self.device))[2].sigmoid().item())
  confidence=float(output['present'].sigmoid().item());attention=output['heat'][0].softmax(-1);grid=torch.tensor([[(i%16+.5)/16,(i//16+.5)/16] for i in range(256)],device=self.device);x,y=map(float,(attention[:,None]*grid).sum(0));kind_prob=output['kind'].softmax(-1)[0];kind='animal' if int(kind_prob.argmax())==0 else 'item';kind_confidence=float(kind_prob.max())
  action,dyaw,dpitch=self.pursuit.decide(self.mem.ticks,confidence,kind,kind_confidence,(x,y),ready>=self.hunt_threshold,state['pitch'],state['meat'])
  state['_hunt_dy']=dyaw;state['_hunt_dp']=dpitch
  self.hunt_stage='attack' if action=='attack' else 'pickup' if kind=='item' and self.pursuit.reason in ('centered_short_step','adaptive_two_axis_aim') else 'search' if action in ('turn_right','look_level') else 'approach'
  self.spatial_diagnostic=dict(confidence=confidence,x=x,y=y,kind=kind,kind_confidence=kind_confidence,distance=float(output['log_distance'].exp().item()),distance_used_for_control=False,controller_reason=self.pursuit.reason,yaw_delta=dyaw,pitch_delta=dpitch)
  if action=='tree_step':
   safe=self._movement_safety('forward',observation,state);action='tree_step' if safe=='forward' else safe
  self.hunt_ready_probability=ready;self.hunt_proposal=action;self.hunt_safety_override=False
  return action

def load_spatial_agent(checkpoint,base,device='cpu'):
 data=torch.load(checkpoint,map_location=device);agent=load_hunting_agent(data['baseline_checkpoint'],base,device);agent.__class__=SpatialHuntingAgentV2 if data.get('controller_version')==2 else SpatialHuntingAgent;agent.reset()
 agent.spatial_net=SpatialHuntNet().to(device).eval();agent.spatial_net.load_state_dict(data['state_dict']);agent.spatial_threshold=data['presence_threshold'];return agent
