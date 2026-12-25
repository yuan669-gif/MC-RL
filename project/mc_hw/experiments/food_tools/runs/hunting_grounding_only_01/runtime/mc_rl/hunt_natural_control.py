"""Natural-scene controller: wide approach gate, strict attack and camera-aware smoothing."""
import math
import numpy as np,torch
from mc_rl.hunt_detection import DetectionHuntingAgent,aim_delta
from mc_rl.hunt_mask import MASK_ACTIONS
from mc_rl.features import pov_array,vectorize
from mc_rl.tasks import TASK_INDEX

def wrap(x):return (x+180)%360-180
class CenterFilter:
 def __init__(self):self.bearing=None;self.pitch=None;self.tick=-1000
 def update(self,center,yaw,pitch,tick):
  scale=2*math.tan(math.radians(65));bearing=yaw+math.degrees(math.atan((center[0]-.5)*scale));vertical=pitch+math.degrees(math.atan((center[1]-.5)*scale))
  if self.bearing is None or tick-self.tick>24 or abs(wrap(bearing-self.bearing))>25 or abs(vertical-self.pitch)>25:self.bearing=bearing;self.pitch=vertical
  else:self.bearing+=.65*wrap(bearing-self.bearing);self.pitch+=.65*(vertical-self.pitch)
  self.tick=tick;return (.5+math.tan(math.radians(np.clip(wrap(self.bearing-yaw),-80,80)))/scale,.5+math.tan(math.radians(np.clip(self.pitch-pitch,-80,80)))/scale)

class ApproachGate:
 def __init__(self):self.active=False
 def update(self,center):
  x,y=(.16,.18) if self.active else (.12,.14);self.active=abs(center[0]-.5)<=x and abs(center[1]-.5)<=y;return self.active

def attack_centered(center):return abs(center[0]-.5)<=.055 and abs(center[1]-.5)<=.065

class NaturalDetectionAgent(DetectionHuntingAgent):
 def reset(self):
  super().reset();self.center_filter=CenterFilter();self.approach_gate=ApproachGate();self.aim_stalls=0;self.best_error=None;self.reject_until=-1;self.approach_steps=0
 def _food_action(self,observation,state,allowed):
  image=pov_array(observation)
  if self.mask_last_meat is not None and state['meat']>self.mask_last_meat:
   self.region.reset();self.mask_history.clear();self.detected=None;self.current_mask=np.zeros((64,64),np.uint8)
  self.mask_last_meat=state['meat'];mask=self.current_mask;has_target=self.detected is not None and mask.sum()>=8 and self.vision_tick-self.last_detection<=12
  if not has_target or self.vision_tick<self.reject_until:
   self.mask_history.clear();self.center_filter=CenterFilter();self.approach_gate=ApproachGate();self.best_error=None;self.aim_stalls=0;self.hunt_stage='search';self.mask_diagnostic=dict(stage='detector_search',reason='aim_no_progress_rescan' if self.vision_tick<self.reject_until else 'no_target',frame_updates=self.frame_updates,detection_updates=self.detection_updates);return 'look_level' if abs(state['pitch'])>30 else 'turn_right'
  vec=vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim];self.hunt_frames.append(image);self.hunt_vectors.append(vec);self.mask_history.append((image,mask,vec));history=list(self.mask_history)
  while len(history)<8:history.insert(0,history[0])
  frames,masks,vectors=map(np.stack,zip(*history));rf=list(self.hunt_frames);rv=list(self.hunt_vectors)
  while len(rf)<8:rf.insert(0,rf[0]);rv.insert(0,rv[0])
  with torch.no_grad():
   logits=self.mask_net(torch.as_tensor(frames[None],device=self.device),torch.as_tensor(masks[None],device=self.device),torch.as_tensor(vectors[None],device=self.device));ready=float(self.hunt_ready_net(torch.as_tensor(np.stack(rf)[None],device=self.device),torch.as_tensor(np.stack(rv)[None],device=self.device))[2].sigmoid().item())
  ys,xs=np.nonzero(mask);raw=(float(xs.mean()/64),float(ys.mean()/64));center=self.center_filter.update(raw,state['yaw'],state['pitch'],self.vision_tick);dy,dp=aim_delta(center);state['_hunt_dy']=dy;state['_hunt_dp']=dp;proposal=MASK_ACTIONS[int(logits.argmax(-1))];approach=self.approach_gate.update(center);attack=attack_centered(raw) and attack_centered(center)
  error=abs(center[0]-.5)+abs(center[1]-.5)
  if not approach:
   self.aim_stalls=self.aim_stalls+1 if self.best_error is not None and error>=self.best_error-.01 else 0;self.best_error=error if self.best_error is None else min(self.best_error,error)
   if self.aim_stalls>=18:
    self.reject_until=self.vision_tick+80;self.region.reset();self.detected=None;self.mask_diagnostic=dict(stage='detector_search',reason='aim_no_progress_rescan',raw_center=raw,filtered_center=center);return 'turn_right'
   action='hunt_servo';reason='outside_approach_band'
  elif self.visual_kind=='animal' and attack and ready>=self.hunt_threshold and self.vision_tick-self.last_strike>=16:
   action='attack';reason='strict_centered_attack';self.last_strike=self.vision_tick
  elif self.visual_kind=='animal' and self.vision_tick-self.last_strike<16:action='noop';reason='attack_cooldown'
  else:
   self.aim_stalls=0;self.best_error=None;self.approach_steps+=1
   if not attack and self.approach_steps%4==0:action='hunt_servo';reason='approach_fine_correction'
   else:action='tree_step' if proposal!='forward_jump' or state['stuck']<3 else 'forward_jump';reason='pickup_detected_item' if self.visual_kind=='item' else 'wide_band_short_approach'
  if action in ('tree_step','forward_jump'):
   safe=self._movement_safety('forward' if action=='tree_step' else action,observation,state);action=action if safe in ('forward','forward_jump') else safe
  self.hunt_stage='attack' if action=='attack' else 'pickup' if self.visual_kind=='item' else 'approach';self.mask_diagnostic=dict(stage='detected_mask_control',controller_version=2,kind=self.visual_kind,confidence=self.detected['confidence'],mask_area=int(mask.sum()),ready=ready,proposal=proposal,controller_reason=reason,raw_center=raw,filtered_center=center,approach_allowed=approach,attack_centered=attack,aim_stalls=self.aim_stalls,frame_updates=self.frame_updates,detection_updates=self.detection_updates);return action
