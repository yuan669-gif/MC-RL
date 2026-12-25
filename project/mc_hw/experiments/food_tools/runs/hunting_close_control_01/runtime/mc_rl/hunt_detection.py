"""RGB-only animal/item heatmaps and high-frequency mask refresh."""
import math
from collections import deque
import numpy as np,torch
from torch import nn
from mc_rl.hunt_mask import MaskHuntingAgent,MaskHuntNet,MASK_ACTIONS,segment_region
from mc_rl.hunting import load_hunting_agent
from mc_rl.features import pov_array,vectorize,snapshot
from mc_rl.tasks import TASK_INDEX

class HuntDetector(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(3,24,3,2,1),nn.ReLU(),nn.Conv2d(24,48,3,2,1),nn.ReLU(),nn.Conv2d(48,64,3,1,1),nn.ReLU(),nn.Conv2d(64,2,1))
 def forward(self,image):return self.net(image.permute(0,3,1,2).float()/255.)
 def locate(self,image,threshold,device='cpu'):
  with torch.no_grad():heat=self(torch.as_tensor(image[None],device=device)).sigmoid()[0].cpu().numpy()
  result=[]
  for kind in range(2):
   y,x=np.unravel_index(heat[kind].argmax(),heat[kind].shape);score=float(heat[kind,y,x])
   if score>=(threshold[kind] if isinstance(threshold,(list,tuple)) else threshold):result.append(dict(kind='animal' if kind==0 else 'item',center=((x+.5)/16,(y+.5)/16),confidence=score))
  return result

def aim_delta(center):
 x,y=center;scale=2*math.tan(math.radians(65));return (float(np.clip(math.degrees(math.atan((x-.5)*scale)),-15,15)),float(np.clip(math.degrees(math.atan((y-.5)*scale)),-12,12)))

def select_detection(detections,recent_attack):
 animals=[d for d in detections if d['kind']=='animal'];items=[d for d in detections if d['kind']=='item' and recent_attack and d['confidence']>=.85]
 return max(animals,key=lambda d:d['confidence']*d.get('verifier_probability',1.)) if animals else max(items,key=lambda d:d['confidence']) if items else None

class DetectionHuntingAgent(MaskHuntingAgent):
 def reset(self):
  super().reset();self.vision_tick=0;self.detected=None;self.current_mask=np.zeros((64,64),np.uint8);self.last_detection=-1000;self.last_detect_call=-1000;self.last_strike=-1000;self.last_center=None;self.frame_updates=0;self.detection_updates=0;self.interruptions=0;self.visual_kind='animal'
 def choose(self,observation,state):
  if self.phase=='food' and self.food_start is not None:
   self._observe_safety(state)
   if state['air']<290:return self._recover_water(state)
   if state['meat']>=2 or state['life']<12 or self.mem.ticks>=10000 or self.mem.ticks-self.food_start>=3000:
    self.food_finished=True;self.phase='survival'
   else:
    from mc_rl.features import MEAT_ITEMS
    if state['meat']>0 and state['food']<=16:return 'eat' if state['hand'] in MEAT_ITEMS else 'equip_meat'
    if state['wooden_sword']>=1 and state['hand']!='wooden_sword':return 'equip_sword'
    return self._food_action(observation,state,set())
  return super().choose(observation,state)
 def _vision(self,observation):
  image=pov_array(observation);self.current_mask=self.region.update(image,self.vision_tick);self.frame_updates+=1
  # Re-detect at least every four actual ticks, immediately if optical flow fails.
  if self.vision_tick-self.last_detect_call>=4 or self.current_mask.sum()<8:
   self.last_detect_call=self.vision_tick;self.detection_updates+=1;found=select_detection(self.detector.locate(image,self.detector_threshold,self.device),self.vision_tick-self.last_strike<160)
   if found is not None:
    self.detected=found;self.last_detection=self.vision_tick;self.last_center=found['center'];self.visual_kind=found['kind'];self.region.arm(image,self.vision_tick,found['center'])
    if self.region.mask is not None:self.current_mask=self.region.mask.copy()
    else:self.current_mask=np.zeros((64,64),np.uint8)
   elif self.vision_tick-self.last_detection>12:
    self.detected=None;self.region.reset();self.current_mask=np.zeros((64,64),np.uint8)
  if self.current_mask.sum()<8:self.detected=None
 def __call__(self,observation,env):
  if env is not self._env:self.reset();self._env=env
  self.vision_tick+=max(1,int(getattr(env,'action_repeat',1)))
  if self.phase=='food':
   self._vision(observation)
   # Interrupt only movement. Attack press/release and crafting remain intact.
   if self.queue and self.pending in ('forward','forward_jump','tree_step'):
    ys,xs=np.nonzero(self.current_mask);lost=len(xs)<8;off_axis=not lost and abs(xs.mean()/64-.5)>.13
    if lost or off_axis:
     self.mem.ticks=max(0,self.mem.ticks-len(self.queue)*max(1,int(getattr(env,'action_repeat',1))));self.queue=[];self.interruptions+=1
  return super().__call__(observation,env)
 def _food_action(self,observation,state,allowed):
  image=pov_array(observation)
  if self.mask_last_meat is not None and state['meat']>self.mask_last_meat:
   self.region.reset();self.mask_history.clear();self.detected=None;self.current_mask=np.zeros((64,64),np.uint8)
  self.mask_last_meat=state['meat'];mask=self.current_mask;has_target=self.detected is not None and mask.sum()>=8 and self.vision_tick-self.last_detection<=12
  if not has_target:
   self.mask_history.clear();self.hunt_stage='search';action='look_level' if abs(state['pitch'])>30 else 'aim_right'
   # No blind advance after a lost target; reacquisition runs during each emitted action.
   self.mask_diagnostic=dict(stage='detector_search',frame_updates=self.frame_updates,detection_updates=self.detection_updates,interruptions=self.interruptions,tracker=self.region.reason);return action
  vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec);self.mask_history.append((image,mask,vec));history=list(self.mask_history)
  while len(history)<8:history.insert(0,history[0])
  frames,masks,vectors=map(np.stack,zip(*history));rf=list(self.hunt_frames);rv=list(self.hunt_vectors)
  while len(rf)<8:rf.insert(0,rf[0]);rv.insert(0,rv[0])
  with torch.no_grad():
   logits=self.mask_net(torch.as_tensor(frames[None],device=self.device),torch.as_tensor(masks[None],device=self.device),torch.as_tensor(vectors[None],device=self.device));ready=float(self.hunt_ready_net(torch.as_tensor(np.stack(rf)[None],device=self.device),torch.as_tensor(np.stack(rv)[None],device=self.device))[2].sigmoid().item())
  ys,xs=np.nonzero(mask);center=(float(xs.mean()/64),float(ys.mean()/64));dy,dp=aim_delta(center);state['_hunt_dy']=dy;state['_hunt_dp']=dp;proposal=MASK_ACTIONS[int(logits.argmax(-1))];centered=abs(center[0]-.5)<=.055 and abs(center[1]-.5)<=.065
  if not centered:action='hunt_servo';reason='center_target'
  elif self.visual_kind=='item':action='tree_step';reason='pickup_detected_item'
  elif ready>=self.hunt_threshold and self.vision_tick-self.last_strike>=16:action='attack';reason='ready_centered_attack';self.last_strike=self.vision_tick
  elif self.vision_tick-self.last_strike<16:action='noop';reason='attack_cooldown'
  else:action='tree_step' if proposal!='forward_jump' or state['stuck']<3 else 'forward_jump';reason='short_approach'
  if action in ('tree_step','forward_jump'):
   safe=self._movement_safety('forward' if action=='tree_step' else action,observation,state);action=action if safe in ('forward','forward_jump') else safe
  self.hunt_stage='attack' if action=='attack' else 'pickup' if self.visual_kind=='item' else 'approach';self.mask_diagnostic=dict(stage='detected_mask_control',kind=self.visual_kind,confidence=self.detected['confidence'],mask_area=int(mask.sum()),ready=ready,proposal=proposal,controller_reason=reason,frame_updates=self.frame_updates,detection_updates=self.detection_updates,interruptions=self.interruptions,tracker=self.region.reason);return action

def load_detection_agent(checkpoint,wood,device='cpu'):
 data=torch.load(checkpoint,map_location=device);mask=torch.load(data['mask_checkpoint'],map_location=device);agent=load_hunting_agent(data['baseline_checkpoint'],wood,device);
 if data.get('controller_version',1) in (4,5):
  from mc_rl.hunt_navigation import NavigationHuntAgent
  agent.__class__=NavigationHuntAgent
 elif data.get('controller_version',1)==3:
  from mc_rl.hunt_ground_control import GroundDetectionAgent
  agent.__class__=GroundDetectionAgent
 elif data.get('controller_version',1)==2:
  from mc_rl.hunt_natural_control import NaturalDetectionAgent
  agent.__class__=NaturalDetectionAgent
 else:agent.__class__=DetectionHuntingAgent
 agent.reset();agent.navigation_version=data.get('controller_version',1);agent.recover_horizontal=bool(data.get('recover_horizontal',False));agent.mask_net=MaskHuntNet(mask['config']).to(device).eval();agent.mask_net.load_state_dict(mask['state_dict']);agent.detector=HuntDetector().to(device).eval();agent.detector.load_state_dict(data['state_dict']);agent.detector_threshold=data['threshold']
 if 'verifier_state_dict' in data:
  from mc_rl.hunt_verifier import CandidateVerifier,VerifiedDetector
  verifier=CandidateVerifier().to(device).eval();verifier.load_state_dict(data['verifier_state_dict']);agent.detector=VerifiedDetector(agent.detector,verifier,data['verifier_threshold'],device)
 return agent
