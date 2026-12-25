"""Ground-only hunting and observed-motion watchdog. No upward camera commands."""
from collections import deque
import numpy as np
from mc_rl.hunt_natural_control import NaturalDetectionAgent,CenterFilter,ApproachGate
from mc_rl.features import snapshot

def ground_camera(camera,pitch):
 camera=np.asarray(camera,dtype=np.float32).copy()
 # Repair a pre-existing skyward pose; otherwise never raise the hunting camera.
 camera[0]=min(10.,-pitch) if pitch<-.1 else float(np.clip(camera[0],0.,max(0.,55.-pitch)))
 return camera

class MotionWatchdog:
 def __init__(self):self.samples=deque();self.last_fire=-1000
 def update(self,tick,x,z,forward):
  self.samples.append((tick,x,z,int(forward)))
  while self.samples and tick-self.samples[0][0]>48:self.samples.popleft()
  if len(self.samples)<2 or tick-self.samples[0][0]<40 or tick-self.last_fire<100:return False
  _,sx,sz,_=self.samples[0];displacement=max(np.hypot(px-sx,pz-sz) for _,px,pz,_ in self.samples);requested=sum(v for _,_,_,v in self.samples)
  if requested>=12 and displacement<.25:self.last_fire=tick;self.samples.clear();return True
  return False

class GroundDetectionAgent(NaturalDetectionAgent):
 def reset(self):
  super().reset();self.motion_watch=MotionWatchdog();self.last_forward=False;self.escape=[];self.motion_resets=0;self.upward_resets=0;self.upward_requests=0;self.upward_blocked=0
 def _discard_target(self,duration):
  self.region.reset();self.detected=None;self.current_mask=np.zeros((64,64),np.uint8);self.mask_history.clear();self.center_filter=CenterFilter();self.approach_gate=ApproachGate();self.reject_until=self.vision_tick+duration
 def _camera_filter(self,camera,pitch):return ground_camera(camera,pitch)
 def __call__(self,observation,env):
  # Parent resets on an environment change before doing any visual processing.
  if env is not self._env:self.reset();self._env=env
  state=snapshot(observation)
  if self.phase=='food' and self.motion_watch.update(self.vision_tick,state['x'],state['z'],self.last_forward):
   self.motion_resets+=1;self._discard_target(120);self.escape=['back','turn_right_big']
   if self.queue and self.pending in ('forward','forward_jump','tree_step'):
    self.mem.ticks=max(0,self.mem.ticks-len(self.queue)*max(1,int(getattr(env,'action_repeat',1))));self.queue=[]
  action=super().__call__(observation,env)
  if self.phase=='food' and 'camera' in action:
   camera=np.asarray(action['camera']);self.upward_blocked+=int(camera[0]<0);action['camera']=self._camera_filter(camera,state['pitch'])
  self.last_forward=bool(action.get('forward',0));return action
 def _food_action(self,observation,state,allowed):
  if self.escape:
   name=self.escape.pop(0);self.mask_diagnostic=dict(stage='detector_search',reason='forward_without_displacement',motion_resets=self.motion_resets);return self._movement_safety(name,observation,state) if name=='back' else name
  if state['pitch']<-.1:
   self._discard_target(16);self.mask_diagnostic=dict(stage='detector_search',reason='restore_skyward_pose_to_horizontal');return 'look_level'
  name=super()._food_action(observation,state,allowed)
  upwards=name in ('aim_up','look_up') or (name=='hunt_servo' and state.get('_hunt_dp',0)<-.1)
  self.upward_requests=self.upward_requests+1 if upwards else 0
  if self.upward_requests>=3:
   self.upward_resets+=1;self.upward_requests=0;self._discard_target(80);self.mask_diagnostic=dict(stage='detector_search',reason='upward_target_rejected',upward_resets=self.upward_resets);return 'turn_right'
  if name=='hunt_servo':state['_hunt_dp']=float(np.clip(state.get('_hunt_dp',0),0,max(0,55-state['pitch'])))
  if name in ('aim_up','look_up') or (name=='look_level' and state['pitch']>0):name='turn_right'
  self.mask_diagnostic.update(controller_version=3,motion_resets=self.motion_resets,upward_resets=self.upward_resets,upward_camera_blocked=self.upward_blocked);return name
