"""Bounded RGB pursuit after an attack attempt. No privileged hit feedback."""
import math,numpy as np
from mc_rl.hunt_navigation import NavigationHuntAgent,relocation_safe
from mc_rl.hunt_natural_control import wrap
from mc_rl.features import snapshot,pov_array

class PursuitMemory:
    def __init__(self):self.bearing=None;self.pitch=None;self.tick=-1000
    def observe(self,center,state,tick):
        scale=2*math.tan(math.radians(65));self.bearing=state['yaw']+math.degrees(math.atan((center[0]-.5)*scale));self.pitch=float(np.clip(state['pitch']+math.degrees(math.atan((center[1]-.5)*scale)),0,55));self.tick=tick
    def compatible(self,center,state):
        if self.bearing is None:return True
        scale=2*math.tan(math.radians(65));bearing=state['yaw']+math.degrees(math.atan((center[0]-.5)*scale));return abs(wrap(bearing-self.bearing))<=45
    def aim(self,state,tick):
        if self.bearing is None or tick-self.tick>96:return None
        age=tick-self.tick;sweep=0 if age<32 else (8 if (age//16)%2 else -8)
        return float(np.clip(wrap(self.bearing-state['yaw'])+sweep,-15,15)),float(np.clip(self.pitch-state['pitch'],-10,10))

class FollowupHuntAgent(NavigationHuntAgent):
    def reset(self):
        super().reset();self.pursuit_memory=PursuitMemory();self.attack_position=None;self.attack_releases=0;self.pursuit_steps=0;self.reacquisition_calls=0;self.sprint_ticks=0
    def active_pursuit(self):return 0<=self.vision_tick-self.last_strike<=240
    def _vision(self,observation):
        if not self.active_pursuit():
            super()._vision(observation)
            if self.detected is not None and self.detected['kind']=='animal':self.pursuit_memory.observe(self.detected['center'],snapshot(observation),self.vision_tick)
            return
        image=pov_array(observation);state=snapshot(observation);self.frame_updates+=1;self.detection_updates+=1;self.last_detect_call=self.vision_tick
        detections=self.detector.locate(image,self.detector_threshold,self.device)
        animals=[d for d in detections if d['kind']=='animal' and self.pursuit_memory.compatible(d['center'],state)]
        items=[d for d in detections if d['kind']=='item']
        found=max(animals,key=lambda d:d['confidence']) if animals else max(items,key=lambda d:d['confidence']) if items else None
        self.current_mask=np.zeros((64,64),np.uint8);self.detected=found
        if found is not None:
            self.last_detection=self.vision_tick;self.last_center=found['center'];self.visual_kind=found['kind'];x,y=[int(np.clip(v*64,0,63)) for v in found['center']]
            # Point ROI for control, not a claim of image segmentation. Fresh RGB confirmation required.
            self.current_mask[max(0,y-2):min(64,y+3),max(0,x-2):min(64,x+3)]=1
            if found['kind']=='animal':self.pursuit_memory.observe(found['center'],state,self.vision_tick)
    def _food_action(self,observation,state,allowed):
        recent=self.active_pursuit() and self.vision_tick>=self.reject_until
        if recent and self.detected is None:
            aim=self.pursuit_memory.aim(state,self.vision_tick)
            if aim is not None:
                self.reacquisition_calls+=1;state['_hunt_dy'],state['_hunt_dp']=aim;self._diag('pursuit_last_bearing_reacquisition',target_age=self.vision_tick-self.pursuit_memory.tick)
                return 'hunt_servo' if abs(aim[0])>2 or abs(aim[1])>2 else 'noop'
        if recent and self.detected is not None and self.detected['kind']=='animal' and self.vision_tick-self.last_strike<16:
            center=self.detected['center'];scale=2*math.tan(math.radians(65));state['_hunt_dy']=float(np.clip(math.degrees(math.atan((center[0]-.5)*scale)),-15,15));state['_hunt_dp']=float(np.clip(math.degrees(math.atan((center[1]-.5)*scale)),-10,10))
            if abs(center[0]-.5)>.10 or abs(center[1]-.5)>.12:self._diag('pursuit_aim_during_attack_cooldown');return 'hunt_servo'
            moved=math.hypot(state['x']-self.attack_position[0],state['z']-self.attack_position[1]) if self.attack_position else 1.
            if self.vision_tick-self.last_strike>=4 and moved<.65 and relocation_safe(pov_array(observation),state):
                safe=self._movement_safety('forward',observation,state)
                if safe=='forward':self.pursuit_steps+=1;self._diag('pursuit_close_knockback_gap_during_cooldown');return 'tree_step'
            self._diag('pursuit_release_attack_cooldown');return 'noop'
        return super()._food_action(observation,state,allowed)
    def __call__(self,observation,env):
        if env is not self._env:self.reset();self._env=env
        state=snapshot(observation)
        # Release the attack key after its first actual tick, rather than waiting through an eight-tick hold.
        if self.phase=='food' and self.queue and self.pending=='attack':
            self.mem.ticks=max(0,self.mem.ticks-len(self.queue)*max(1,int(getattr(env,'action_repeat',1))));self.queue=[];self.attack_releases+=1
        action=super().__call__(observation,env)
        if action.get('attack',0):self.attack_position=(state['x'],state['z'])
        if self.phase=='food' and self.active_pursuit() and action.get('forward',0) and self.detected is not None and self.detected['kind']=='animal' and self.vision_tick-self.last_detection<=4 and relocation_safe(pov_array(observation),state):
            if 'sprint' in action:action['sprint']=1;self.sprint_ticks+=1
        self.mask_diagnostic=dict(getattr(self,'mask_diagnostic',{}),attack_releases=self.attack_releases,pursuit_steps=self.pursuit_steps,reacquisition_calls=self.reacquisition_calls,sprint_ticks=self.sprint_ticks)
        return action
