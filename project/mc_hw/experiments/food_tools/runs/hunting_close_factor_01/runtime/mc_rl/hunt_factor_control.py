from collections import deque
"""Bounded relocation search and verified-point approach; frozen perception weights."""
import math
import numpy as np,torch
from mc_rl.hunt_ground_control import GroundDetectionAgent,ground_camera
from mc_rl.hunt_natural_control import CenterFilter,attack_centered,wrap
from mc_rl.hunt_detection import aim_delta
from mc_rl.features import pov_array,vectorize
from mc_rl.tasks import TASK_INDEX

def relocation_safe(image,state):
 if state['life']<12 or state['air']<290 or state.get('damage_recent',0)>=.5:return False
 rgb=np.asarray(image,dtype=float)/255.;r,g,b=rgb[42:62,18:46].transpose(2,0,1);water=((b>r*1.25)&(b>g*1.12)&(b>.25)).mean();sky=((b>.65)&(g>.5)&(r>.35)&(b>r*1.1)).mean();lava=((r>.65)&(r>g*1.7)&(g>b*1.5)).mean();return water<.12 and sky<.25 and lava<.05

class SearchRelocator:
 def __init__(self):self.last_yaw=None;self.scan=0.;self.scan_start=None;self.origin=None;self.start=None;self.steps=0;self.relocations=0;self.reason='scan'
 def reset_scan(self,state,tick):self.last_yaw=state['yaw'];self.scan=0.;self.scan_start=tick;self.origin=None;self.start=None;self.steps=0
 def decide(self,state,tick,safe):
  if self.scan_start is None:self.reset_scan(state,tick)
  if self.origin is not None:
   distance=math.hypot(state['x']-self.origin[0],state['z']-self.origin[2]);drop=state['y']-self.origin[1]
   if not safe or drop<-.5:self.reset_scan(state,tick);self.reason='relocation_aborted_safety';return 'turn_right'
   if distance>=2 or tick-self.start>=24:self.reset_scan(state,tick);self.reason='relocation_completed';return 'turn_right'
   if tick-self.start>=8 and distance<.25:self.reset_scan(state,tick);self.reason='relocation_blocked';return 'turn_right_big'
   self.steps+=1;self.reason='bounded_search_step';return 'tree_step'
  self.scan+=abs(wrap(state['yaw']-self.last_yaw));self.last_yaw=state['yaw']
  if self.scan>=300 and tick-self.scan_start>=120:
   if safe:self.origin=(state['x'],state['y'],state['z']);self.start=tick;self.steps=1;self.relocations+=1;self.reason='start_search_relocation';return 'tree_step'
   self.scan=240.;self.reason='unsafe_heading_continue_scan';return 'turn_right'
  self.reason='scan_for_verified_target';return 'turn_right'

def horizontal_camera(camera,pitch):
 result=np.asarray(camera,np.float32).copy();result[0]=min(10.,-pitch) if pitch<0 else float(np.clip(result[0],-pitch,max(0,55-pitch)));return result

class AttackBudget:
 def __init__(self):self.count=0;self.bearing=None;self.origin=None;self.until=-1;self.last_meat=None;self.resets=0
 def observe_meat(self,meat):
  if self.last_meat is not None and meat>self.last_meat:self.count=0;self.until=-1;self.bearing=None;self.origin=None
  self.last_meat=meat
 def same_target(self,bearing,x,z):return self.bearing is not None and abs(wrap(bearing-self.bearing))<35 and math.hypot(x-self.origin[0],z-self.origin[1])<3
 def blocked(self,tick,bearing,x,z):return tick<self.until and self.same_target(bearing,x,z)
 def strike(self,tick,bearing,x,z):
  if not self.same_target(bearing,x,z) or tick>=self.until>0:self.count=0;self.until=-1
  self.bearing=bearing;self.origin=(x,z);self.count+=1
  if self.count>=6:self.until=tick+240;self.resets+=1

class FactorControlAgent(GroundDetectionAgent):
 def reset(self):
  super().reset();self.search_plan=SearchRelocator();self.nav_filter=CenterFilter();self.target_bearing=None;self.target_seen_count=0;self.nav_last_meat=None;self.nav_aim_start=None;self.nav_best_error=None;self.nav_attempts=0;self.last_navigation_reason='initial';self.nav_level_initialized=False;self.tracking_origin=None;self.attack_budget=AttackBudget();self.nav_disengagements=0;self.close_history=deque(maxlen=4)
 def _camera_filter(self,camera,pitch):
  if getattr(self,'recover_horizontal',False):
   return horizontal_camera(camera,pitch)
  return ground_camera(camera,pitch)
 def _diag(self,reason,**extra):
  self.last_navigation_reason=reason;self.mask_diagnostic=dict(stage='navigation_search' if reason.startswith(('scan','search','unsafe','relocation','no_')) else 'verified_point_control',controller_version=getattr(self,'navigation_version',4),controller_reason=reason,relocations=self.search_plan.relocations,scan_degrees=self.search_plan.scan,attack_attempts=self.attack_budget.count,attack_budget_resets=self.attack_budget.resets,disengagements=self.nav_disengagements,motion_resets=self.motion_resets,upward_resets=self.upward_resets,**extra)
 def _nav_search(self,observation,state):
  safe=relocation_safe(pov_array(observation),state);name=self.search_plan.decide(state,self.vision_tick,safe)
  if name=='tree_step':
   checked=self._movement_safety('forward',observation,state);name='tree_step' if checked=='forward' else checked
  self.hunt_stage='search';self._diag('search_'+self.search_plan.reason);return name
 def _vision(self,observation):
  super()._vision(observation)
  if self.vision_tick%4==0:
   from mc_rl.features import snapshot
   state=snapshot(observation);target=self.detected;center=target['center'] if target is not None else (.5,.5);confidence=target['confidence'] if target is not None else 0.
   self.close_history.append((pov_array(observation),np.array([state['pitch']/90,center[0],center[1],confidence],np.float32)))
 def _food_action(self,observation,state,allowed):
  self.attack_budget.observe_meat(state['meat'])
  if getattr(self,'recover_horizontal',False) and not self.nav_level_initialized:
   if abs(state['pitch'])>2:
    state['_hunt_dp']=float(np.clip(-state['pitch'],-15,15));state['_hunt_dy']=0.;self._diag('initialize_horizontal_hunting_view');return 'hunt_servo'
   self.nav_level_initialized=True;self._discard_target(0)
  if self.escape:
   name=self.escape.pop(0);self._diag('relocation_motion_watchdog_escape');return self._movement_safety(name,observation,state) if name=='back' else name
  if state['pitch']<-.1:self._diag('repair_initial_skyward_pose');return 'look_level'
  if getattr(self,'recover_horizontal',False) and state['pitch']>3 and (self.detected is None or self.vision_tick<self.reject_until):
   state['_hunt_dp']=-min(10.,state['pitch']);state['_hunt_dy']=0.;self._diag('recover_horizontal_for_search');return 'hunt_servo'
  if self.nav_last_meat is not None and state['meat']>self.nav_last_meat:self._discard_target(8)
  self.nav_last_meat=state['meat'];target=self.detected;valid=target is not None and self.current_mask.sum()>=8 and self.vision_tick-self.last_detection<=12 and self.vision_tick>=self.reject_until
  if not valid:
   self.target_seen_count=0;self.target_bearing=None;self.nav_aim_start=None;self.nav_best_error=None;return self._nav_search(observation,state)
  raw=tuple(target['center']);center=self.nav_filter.update(raw,state['yaw'],state['pitch'],self.vision_tick);dy,dp=aim_delta(center);bearing=state['yaw']+dy
  self.target_seen_count=self.target_seen_count+1 if self.target_bearing is not None and abs(wrap(bearing-self.target_bearing))<25 else 1;self.target_bearing=bearing;state['_hunt_dy']=dy;state['_hunt_dp']=dp
  full_bearing=state['yaw']+math.degrees(math.atan((center[0]-.5)*2*math.tan(math.radians(65))))
  target_pitch=state['pitch']+math.degrees(math.atan((center[1]-.5)*2*math.tan(math.radians(65))))
  if getattr(self,'recover_horizontal',False) and target_pitch<-.5:
   self.upward_resets+=1;self._discard_target(40);self._diag('above_horizon_target_rejected',target_pitch=target_pitch);return 'turn_right'
  if self.attack_budget.blocked(self.vision_tick,full_bearing,state['x'],state['z']):
   self.nav_disengagements+=1;self._discard_target(40);self.search_plan.reset_scan(state,self.vision_tick);self.search_plan.scan=300.;self.search_plan.scan_start=self.vision_tick-120;self._diag('attack_no_gain_disengage');return 'turn_right_big'
  if self.tracking_origin is None:self.tracking_origin=(state['x'],state['z'])
  elif math.hypot(state['x']-self.tracking_origin[0],state['z']-self.tracking_origin[1])>=.75:
   self.search_plan.reset_scan(state,self.vision_tick);self.tracking_origin=(state['x'],state['z'])
  if dp<-.5 and not getattr(self,'recover_horizontal',False):
   self.upward_resets+=1;self._discard_target(40);self._diag('above_view_target_rejected');return 'turn_right'
  if self.target_seen_count<2:self._diag('confirm_target_before_motion',center=center,verifier_probability=target.get('verifier_probability'));return 'hunt_servo'
  # Coarse approach uses the verified detector point, not the potentially leaf-biased mask centroid.
  if abs(center[0]-.5)>.12 or abs(center[1]-.5)>.18:
   error=abs(center[0]-.5)+abs(center[1]-.5)
   if self.nav_aim_start is None:self.nav_aim_start=self.vision_tick;self.nav_best_error=error
   if error<self.nav_best_error-.025:self.nav_aim_start=self.vision_tick;self.nav_best_error=error
   if self.vision_tick-self.nav_aim_start>=96:
    self._discard_target(80);self.nav_aim_start=None;self._diag('aim_failed_rescan');return 'turn_right'
   self._diag('aim_verified_point',center=center);return 'hunt_servo'
  self.nav_aim_start=None;image=pov_array(observation);history=list(self.close_history)
  if not history:history=[(image,np.array([state['pitch']/90,raw[0],raw[1],target['confidence']],np.float32))]
  while len(history)<4:history.insert(0,history[0])
  images,values=map(np.stack,zip(*history))
  with torch.no_grad():output=self.close_net(torch.as_tensor(images[None]),torch.as_tensor(values[None]));distance=output['range'].softmax(-1)[0].numpy();alignment=float(output['alignment'].softmax(-1)[0,1]);attack=float(output['attack'].softmax(-1)[0,1]);prob=np.array([distance[2],0.,attack if alignment>=self.alignment_threshold and distance[2]<.5 else 0.])
  ready=float(prob[2]);self.hunt_threshold=self.close_threshold
  animal=target['kind']=='animal';ys,xs=np.nonzero(self.current_mask);mask_center=(float(xs.mean()/64),float(ys.mean()/64));strict=attack_centered(raw) and attack_centered(mask_center)
  if animal and strict and ready>=self.hunt_threshold and self.vision_tick-self.last_strike>=16:self.attack_budget.strike(self.vision_tick,full_bearing,state['x'],state['z']);self.last_strike=self.vision_tick;self.hunt_stage='attack';self._diag('verified_centered_attack',center=center,ready=ready);return 'attack'
  if self.vision_tick-self.last_strike<16:self._diag('attack_cooldown',center=center,ready=ready);return 'noop'
  self.hunt_stage='pickup' if not animal else 'approach';self.nav_attempts+=1
  if self.nav_attempts%4==0 and not strict:self._diag('fine_aim_between_short_steps',center=center,ready=ready);return 'hunt_servo'
  if animal and float(prob[0])<.65:
   self._diag('close_stop_and_aim',center=center,ready=ready,close_probabilities=prob.tolist());return 'hunt_servo' if abs(dy)>1 or abs(dp)>1 else 'noop'
  checked=self._movement_safety('forward',observation,state);name='tree_step' if checked=='forward' else checked;self._diag('verified_target_short_approach' if animal else 'detected_item_pickup',center=center,ready=ready);return name
