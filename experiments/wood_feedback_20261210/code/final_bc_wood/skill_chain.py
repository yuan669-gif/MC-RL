"""Standard-observation hierarchy: learned wood navigation, explicit recipes, learned survival.
Recipe rules are disclosed; they are not claimed as learned skills.
"""
import math
import numpy as np
import torch
from final_bc_wood.agents import MacroAgent
from final_bc_wood.features import vectorize, pov_array, MEAT_ITEMS
from final_bc_wood.macros import MACROS, MACRO_INDEX, action_mask
from final_bc_wood.models import load_checkpoint,to_tensors
from final_bc_wood.tasks import TASK_INDEX

class SkillChainAgent(MacroAgent):
    def __init__(self,wood_model,survival_model,device='cpu',seed=0,wood_deadline=10000):
        self.wood_model=wood_model.to(device).eval()
        self.survival_model=survival_model.to(device).eval()
        self.device=device;self.seed=seed;self.wood_deadline=wood_deadline
        self.deterministic=False
        self.learned_wood_only=False
        self.visual_detector=None
        self.underside_detector=None
        self.food_model=None
        self.attack_gate=None
        super().__init__('survive_day')
    def reset(self):
        super().reset();torch.manual_seed(self.seed)
        from final_bc_wood.wood_feedback import WoodFeedback
        self.wood_feedback = WoodFeedback()
        self.phase='wood';self.collected_logs=0;self.last_log=0
        self.place_attempts=0;self.tool_attempts=0;self.wood_decisions=0
        self.phase_history=[]
        self.last_gain_tick=0;self.chop_without_gain=0
        self.camera_streak=0;self.walk_commit=0
        self.eating=False
        self.food_start=None;self.food_turns=0
        self.food_finished=False;self.food_resume='wood'
        self.recipe_failures=0;self.recipe_signature=None;self.recipe_action=None
        self.wood_escape=[];self.wood_camera_run=0
        self.tree_follow_until=0;self.tree_follow_yaw=0;self.tree_follow_pitch=0;self.tree_follow_chops=0
        self.tree_coordinate=None;self.tree_base_anchor=None;self.tree_approach=None;self.tree_approach_tick=0
        self.tree_chop_anchor=None;self.tree_targets=[];self.tree_target_index=0;self.tree_target_hits=0
        self.water_detours=0
        self.water_retry_after=0;self.water_anchor=None
        self.last_dry_position=None;self.water_recovery_until=0
        self.late_craft_used=False;self.late_craft_until=0
        self.safety_last_pos=None;self.safety_move_stalls=0;self.safety_dig_stalls=0
    def _policy(self,model,observation,state,task,allowed=None):
        mask=action_mask(state)
        if allowed is not None:
            mask &= np.asarray([name in allowed for name in MACROS])
        if not mask.any():return 'look_level'
        batch={'vec':vectorize(state,TASK_INDEX[task])[None],
               'pov':pov_array(observation)[None],'mask':mask[None]}
        with torch.no_grad():
            a,_,_=model.act(to_tensors(batch,self.device),deterministic=False)
        return MACROS[int(a[0])]
    def choose(self,observation,state):
        self._observe_safety(state)
        gain=max(0,state['log']-self.last_log)
        self.collected_logs+=gain
        if gain:
            self.last_gain_tick=self.mem.ticks;self.chop_without_gain=0
            self.tree_follow_until=self.mem.ticks+480
            self._start_tree_follow(state)
            self.tree_follow_chops=0;self.wood_escape=[]

        self.last_log=state['log']
        if state['air']<290 or self.mem.ticks<self.water_recovery_until:
            return self._recover_water(state)

        if state['food']>=20 or state['meat']<1:self.eating=False
        if state['food']<=16 or (state['life']<18 and state['food']<20):
            self.eating=state['meat']>=1
        if self.eating:
            if state['hand'] not in MEAT_ITEMS or state.get(state['hand'],0)<1:
                return 'equip_meat'
            return 'eat'
        if self.phase not in ('survival','food') and (state['wooden_sword']>=1 and state['wooden_pickaxe']>=1):
            self.phase='survival';self.phase_history.append((self.mem.ticks,'tools_complete'))
        if self.mem.ticks>=self.wood_deadline and self.phase!='food':
            missing=state['wooden_sword']<1 or state['wooden_pickaxe']<1
            ready=state['planks']+4*state['log']>=self._required_planks(state)
            safe=state['life']>=12 and state['air']>=290
            if (missing and ready and safe and not self.late_craft_used
                    and self.mem.ticks<13000 and self.recipe_failures<18):
                self.late_craft_used=True
                self.late_craft_until=min(self.mem.ticks+600,13000)
                self.phase_history.append((self.mem.ticks,'late_craft_start'))
            if missing and ready and safe and self.mem.ticks<self.late_craft_until:
                self.phase='craft'
            else:self.phase='survival'
        if state['life']<8 and self.phase!='food':self.phase='survival'
        # Reserve daylight for food as soon as the sword is ready.
        if (self.food_model is not None and not self.food_finished and self.phase!='food'
                and self.mem.ticks<9000 and state['life']>=12 and state['air']>=290
                and state['wooden_sword']>=1 and state['wooden_pickaxe']>=1):
            self.food_resume='craft' if state['wooden_sword']>=1 else self.phase
            self.phase='food';self.food_start=self.mem.ticks
            self.phase_history.append((self.mem.ticks,'food_start'))
        if self.phase=='food':
            if (self.mem.ticks>=10000 or self.mem.ticks-self.food_start>=3000
                    or state['life']<12 or state['air']<290 or state['meat']>=2):
                self.food_finished=True;self.phase=('survival' if self.mem.ticks>=self.wood_deadline or state['life']<8 else self.food_resume)
                self.phase_history.append((self.mem.ticks,'food_end'))
            else:
                if state['wooden_sword']>=1 and state['hand']!='wooden_sword':return 'equip_sword'
                allowed={'forward','forward_jump','back','turn_left','turn_right',
                         'turn_left_big','turn_right_big','look_up','look_down','look_level','attack'}
                if abs(state['pitch'])>35:return 'look_level'
                action=self._food_action(observation,state,allowed)
                if action.startswith(('turn_','look_')):
                    self.food_turns+=1
                    if self.food_turns>=6:
                        self.food_turns=0
                        return 'forward_jump'
                else:self.food_turns=0
                return action
        if self.phase=='survival':
            if state['wooden_sword']>=1 and state['hand']!='wooden_sword':return 'equip_sword'
            allowed={n for n in MACROS if not n.startswith(('craft_','place_')) and n!='smelt_meat'}
            if self.safety_dig_stalls>=3:allowed.discard('dig_down')
            protected=state.get('sky',1)<.5 and state.get('dy',0)<=-2 and self.mem.sealed>=1
            if protected and state.get('damage_recent',0)<.5:allowed.discard('dig_down')
            if state.get('damage_recent',0)>=1 and self.mem.ticks>=12000:
                if state['dirt']+state['cobblestone']>=1:return 'seal_above'
                if state['wooden_sword']>=1:return 'attack'
                return self._movement_safety('forward_jump',observation,state)
            action=self._policy(self.survival_model,observation,state,'survive_day',allowed)
            return self._movement_safety(action,observation,state)
        action=self._tool_action(state)
        if action is not None:return action
        self.wood_decisions+=1
        if self.learned_wood_only:
            return self._learned_wood_action(observation,state)

        follow=self._follow_tree(state,observation)
        if follow is not None:return follow
        if self.wood_escape:
            action=self._safe_wood(self.wood_escape.pop(0),observation,state)
            if action=='chop':self._remember_chop(state)
            return action
        guided=self._visual_wood(observation,state) if self.visual_detector is not None else None
        allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big',
                 'turn_right_big','look_up','look_down','look_level','chop','attack'}
        if state['pitch']>25:allowed.discard('look_down')
        if state['pitch']<-55:allowed.discard('look_up')
        action=guided or self._policy(self.wood_model,observation,state,'wood',allowed)
        action=self._safe_wood(self._guard_wood(action,state),observation,state)
        if action=='chop':self._remember_chop(state)
        return action

    def _learned_wood_action(self,observation,state):
        allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big',
                 'turn_right_big','look_up','look_down','look_level','chop','attack'}
        proposal=self._policy(self.wood_model,observation,state,'wood',allowed)
        action=self.wood_feedback.filter(proposal,state,self.mem.ticks,self.pending)
        if self.wood_feedback.reason:
            self.phase_history.append((self.mem.ticks,'wood_'+self.wood_feedback.reason))
        return self._movement_safety(action,observation,state)

    def _guard_wood(self,action,state):
        # A bounded number of continuous swings allows a log to break, but cannot
        # trap the agent on a misclassified grass/dirt patch for the entire day.
        if action in ('chop','attack'):
            self.chop_without_gain+=1;self.wood_camera_run=0
            if self.chop_without_gain>=8:
                self.chop_without_gain=0
                self.wood_escape=['turn_right_big','forward','forward','look_level']
                self.phase_history.append((self.mem.ticks,'wood_no_gain_escape'))
                return 'back'
            # Sweep upwards once to reach the next log after removing a lower one.
            if self.chop_without_gain==4 and state['pitch']>-50:return 'look_up'
            return action
        if action.startswith(('turn_','aim_','look_')):
            self.wood_camera_run+=1
            if self.wood_camera_run>=6:
                self.wood_camera_run=0
                self.wood_escape=['forward']
                return 'forward'
        else:self.wood_camera_run=0
        return action

    @staticmethod
    def _tree_pitch_targets(anchor,reach=4.0,position=None):
        # First-block center heights are hypotheses, not privileged coordinates.
        # Each hypothesis must lie on the recorded view ray and within reach.
        eye=anchor['y']+1.62
        tangent=math.tan(math.radians(anchor['pitch']))
        targets=[]
        for level in range(-1,4):
            center=math.floor(anchor['y'])+level+.5
            if abs(tangent)>.05:
                distances=[(eye-center)/tangent]
            else:
                if abs(center-eye)>.5:continue
                distances=[1.,2.,3.]
            for distance in distances:
                if distance<.4 or math.hypot(distance,center-eye)>reach:continue
                for up in (1,2):
                    height=center+up
                    current_eye=eye;horizontal=distance
                    if position is not None:
                        yaw=math.radians(anchor['yaw'])
                        tx=anchor['x']-math.sin(yaw)*distance
                        tz=anchor['z']+math.cos(yaw)*distance
                        horizontal=math.hypot(tx-position['x'],tz-position['z'])
                        current_eye=position['y']+1.62
                    if math.hypot(horizontal,height-current_eye)>reach:continue
                    angle=math.degrees(math.atan2(current_eye-height,max(horizontal,.05)))
                    bounds=sorted(math.degrees(math.atan2(current_eye-h,max(horizontal,.05))) for h in (height-.45,height+.45))
                    if -80<=angle<anchor['pitch']-2:
                        targets.append({'pitch':angle,'bounds':bounds,'distance':distance,'height':height,'up':up})
        # Try the immediately adjacent block before the second higher block.
        targets.sort(key=lambda t:(t['up'],abs(t['pitch']-anchor['pitch'])))
        return targets

    def _start_tree_follow(self,state):
        anchor=self.tree_chop_anchor
        if (self.tree_coordinate is not None and self.tree_coordinate['level']==1
                and anchor is not None and self.mem.ticks-anchor['tick']<=160
                and self._matches_tree(anchor,self.tree_coordinate['base_y']+1)):
            self.tree_coordinate['level']=2
            self.tree_approach={k:state[k] for k in ('x','y','z')}
            self.tree_approach_tick=self.mem.ticks
            self.tree_targets=[];self.tree_target_index=0;self.tree_target_hits=0
            self.phase_history.append((self.mem.ticks,'third_log_approach'))
            return
        self.tree_approach=None;self.tree_base_anchor=None;self.tree_coordinate=None
        self.tree_targets=[];self.tree_target_index=0;self.tree_target_hits=0
        if anchor is None or self.mem.ticks-anchor['tick']>160:
            self.tree_follow_until=0
            return
        if math.dist((state['x'],state['y'],state['z']),(anchor['x'],anchor['y'],anchor['z']))>.5:
            self.tree_follow_until=0
            return
        self.tree_base_anchor=dict(anchor)
        self.tree_targets=[t for t in self._tree_pitch_targets(anchor) if t['up']==1]
        self.tree_follow_yaw=anchor['yaw']
        if self.tree_targets:
            # Coordinate remains an estimate until standard RGB confirms the block.
            selected=min(self.tree_targets,key=lambda t:abs(t['distance']-2.))
            yaw=math.radians(anchor['yaw'])
            self.tree_coordinate={'x':anchor['x']-math.sin(yaw)*selected['distance'],
                                  'z':anchor['z']+math.cos(yaw)*selected['distance'],
                                  'base_y':selected['height']-1,'level':1}


    def _coordinate_targets(self,state,level):
        target=self.tree_coordinate
        if target is None:return []
        distance=math.hypot(target['x']-state['x'],target['z']-state['z'])
        height=target['base_y']+level;eye=state['y']+1.62
        if math.hypot(distance,height-eye)>4:return []
        angle=math.degrees(math.atan2(eye-height,max(distance,.05)))
        bounds=sorted(math.degrees(math.atan2(eye-h,max(distance,.05))) for h in (height-.45,height+.45))
        return [{'pitch':angle,'bounds':bounds,'distance':distance,'height':height,'up':level}]

    def _matches_tree(self,anchor,height):
        target=self.tree_coordinate
        if target is None:return False
        dx,dz=target['x']-anchor['x'],target['z']-anchor['z']
        distance=math.hypot(dx,dz)
        yaw=math.degrees(math.atan2(-dx,dz))
        delta=(yaw-anchor['yaw']+180)%360-180
        bounds=sorted(math.degrees(math.atan2(anchor['y']+1.62-h,max(distance,.05))) for h in (height-.5,height+.5))
        return abs(delta)<=15 and bounds[0]-5<=anchor['pitch']<=bounds[1]+5

    def _follow_tree(self,state,observation=None):
        if self.mem.ticks>=self.tree_follow_until or state['log']>=3:return None
        if state['air']<290 or state['life']<8:
            self.tree_follow_until=0
            return None
        if self.tree_approach is not None:
            yaw=math.radians(self.tree_follow_yaw)
            dx=state['x']-self.tree_approach['x'];dz=state['z']-self.tree_approach['z']
            advanced=-math.sin(yaw)*dx+math.cos(yaw)*dz
            if abs(state['y']-self.tree_approach['y'])>.5 or self.mem.ticks-self.tree_approach_tick>160:
                self.tree_approach=None;self.tree_follow_until=0
                return None
            if advanced<.95:
                delta=(self.tree_follow_yaw-state['yaw']+180)%360-180
                if abs(delta)>5:return 'aim_right' if delta>0 else 'aim_left'
                if abs(state['pitch'])>15:return 'look_level'
                action=self._safe_wood('forward',observation or {},state)
                if action=='forward':return 'tree_step'
                if action=='chop':
                    self._remember_chop(state)
                    return action
                self.tree_approach=None;self.tree_follow_until=0
                return action
            self.tree_targets=self._coordinate_targets(state,2)
            self.tree_target_index=0;self.tree_target_hits=0
            self.tree_approach=None
            self._remember_chop(state)
        anchor=self.tree_chop_anchor
        if anchor is not None and math.dist((state['x'],state['y'],state['z']),(anchor['x'],anchor['y'],anchor['z']))>.5:
            self.tree_follow_until=0
            return None
        if self.tree_coordinate is not None:
            target=self.tree_coordinate
            self.tree_follow_yaw=math.degrees(math.atan2(-(target['x']-state['x']),target['z']-state['z']))
            self.tree_targets=self._coordinate_targets(state,target['level'])
        delta=(self.tree_follow_yaw-state['yaw']+180)%360-180
        if abs(delta)>5:return 'aim_right' if delta>0 else 'aim_left'
        if self.tree_target_index>=len(self.tree_targets):
            self.tree_follow_until=0
            return None
        target=self.tree_targets[self.tree_target_index]
        difference=target['pitch']-state['pitch']
        if abs(difference)>.5:
            state['_tree_target_pitch']=target['pitch']
            return 'tree_aim'
        # Reach constrains angles; RGB confirmation decides whether a log is actually there.
        confirmed=self._confirm_log(observation,state)
        if confirmed and self.tree_target_hits<2:
            self.tree_target_hits+=1
            self._remember_chop(state)
            return 'chop'
        self.tree_target_index+=1;self.tree_target_hits=0
        return 'noop'

    def _confirm_log(self,observation,state):
        if observation is None:return False
        x=torch.as_tensor(pov_array(observation),device=self.device).permute(2,0,1)[None].float()/255
        with torch.no_grad():
            if self.visual_detector is not None:
                score=float(self.visual_detector(x).sigmoid()[0,0,26:30,26:30].mean())
                if score>.7:return True
            # Upward/end-grain recognition is local to a reachable third-log target.
            if (self.underside_detector is not None and self.tree_coordinate is not None
                    and self.tree_coordinate['level']==2 and state['pitch']<-15
                    and self._coordinate_targets(state,2)):
                score=float(self.underside_detector(x).sigmoid()[0,0,26:30,26:30].mean())
                return score>.8
        return False

    def _remember_chop(self,state):
        self.tree_chop_anchor={k:state[k] for k in ('x','y','z','yaw','pitch')}
        self.tree_chop_anchor['tick']=self.mem.ticks

    def _safe_wood(self,action,observation,state):
        # Inspect standard RGB again for every queued movement.
        if state['air']<290:
            self.wood_escape=[]
            if abs(state['pitch'])>20:return 'look_level'
            return 'forward_jump'
        if action not in ('forward','forward_jump','back'):return action
        rgb=pov_array(observation).astype(np.float32)/255
        r,g,b=rgb.transpose(2,0,1)
        blue=(b>r*1.25)&(b>g*1.12)&(b>.25)
        # Avoid stepping into a visible water surface; do not label the sky.
        water=float(blue[40:60,18:46].mean())
        if water<.05 and state['air']>=290 and state['sky']>.5 and state['life']>=12:
            self.last_dry_position=(state['x'],state['y'],state['z'])
        if water<=.22 and action!='back':
            if self.water_anchor is not None:
                moved=math.hypot(state['x']-self.water_anchor[0],state['z']-self.water_anchor[1])
                if moved>=3:self.water_detours=0;self.water_anchor=None
        if action!='back' and water>.22:
            # Do not replace a route on every observation. Repeated failure
            # increases retreat distance; clear the retry history after real progress.
            if self.mem.ticks<self.water_retry_after:return 'turn_right_big'
            if self.water_anchor is None:self.water_anchor=(state['x'],state['z'])
            self.wood_camera_run=0;self.water_detours+=1
            turn='turn_right_big' if self.water_detours%2 else 'turn_left_big'
            self.wood_escape=[turn]*2+['look_level']
            self.water_retry_after=self.mem.ticks+160
            if self.water_detours>=4:
                self.phase='wood';self.wood_escape=[]
                self.water_recovery_until=self.mem.ticks+320
                self.water_detours=0;self.water_anchor=None
                self.water_retry_after=self.water_recovery_until
                self.phase_history.append((self.mem.ticks,'water_recovery_restart'))
            else:self.phase_history.append((self.mem.ticks,'wood_water_detour'))
            return turn
        if state['stuck']>=6 and action!='back':
            green=(g>r*1.08)&(g>b*1.08)&(g>.07)
            # Close foliage can occlude the trunk. Clear it rather than jumping forever.
            if float(green[20:46,20:44].mean())>.3:
                return self._guard_wood('chop',state)
            if state['stuck']>=12:
                self.wood_escape=['forward','forward']
                return 'turn_right_big'
        return action

    def _observe_safety(self,state):
        pos=(state['x'],state['y'],state['z'])
        if self.safety_last_pos is not None:
            old=self.safety_last_pos
            if self.pending in ('forward','forward_jump','back','swim_left','swim_right'):
                moved=math.dist(pos,old)
                self.safety_move_stalls=self.safety_move_stalls+1 if moved<.12 else 0
            elif self.pending not in ('turn_left','turn_right','turn_left_big','turn_right_big'):
                self.safety_move_stalls=0
            if self.pending=='dig_down':
                self.safety_dig_stalls=self.safety_dig_stalls+1 if old[1]-pos[1]<.1 else 0
            elif self.pending not in ('look_level','look_up','look_down'):
                self.safety_dig_stalls=0
        self.safety_last_pos=pos

    def _movement_safety(self,action,observation,state):
        # This layer never chooses or aims at trees; BC retains those decisions.
        if action not in ('forward','forward_jump','back'):return action
        im=pov_array(observation).astype(np.float32)/255
        r,g,b=im.transpose(2,0,1)
        water=float(((b>r*1.25)&(b>g*1.12)&(b>.25))[40:60,18:46].mean())
        if state['air']>=290 and water<.05 and state.get('sky',1)>.5:
            self.last_dry_position=(state['x'],state['y'],state['z'])
        if action!='back' and state['air']>=290 and water>.22:
            self.phase_history.append((self.mem.ticks,'safety_water_avoid'))
            return 'turn_right_big'
        if self.safety_move_stalls>=3:
            self.safety_move_stalls=0
            return 'turn_left_big'
        return action

    def _recover_water(self,state):
        # Standard position and remembered dry ground only; never read privileged terrain.
        if state['air']<290 and self.safety_move_stalls>=3:
            return 'swim_left' if (self.mem.ticks//64)%2==0 else 'swim_right'
        target=self.last_dry_position or self.mem.spawn
        if target is not None:
            dx,dz=target[0]-state['x'],target[2]-state['z']
            if math.hypot(dx,dz)>.75:
                yaw=math.degrees(math.atan2(-dx,dz))
                delta=(yaw-state['yaw']+180)%360-180
                # Limit stationary turning while oxygen is critical.
                if abs(delta)>35 and state['air']>60:
                    return 'turn_right_big' if delta>0 else 'turn_left_big'
            elif state['air']>=290:
                self.water_recovery_until=0
                return 'look_level'
        if abs(state['pitch'])>25 and state['air']>60:return 'look_level'
        return 'forward_jump' if state['air']<290 else 'forward'

    def _required_planks(self,state):
        sword=state['wooden_sword']<1;pick=state['wooden_pickaxe']<1
        if not sword and not pick:return 0
        sticks=int(sword)+2*int(pick)
        table=self.mem.table_pos is not None or state['crafting_table']>=1
        return (2*int(sword)+3*int(pick)+(0 if table else 4)
                +2*int(state['stick']<sticks))

    def _tool_action(self,state):
        # Confirm the previous recipe using observed inventory, never an attempt counter alone.
        keys=('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe')
        signature=tuple(state[k] for k in keys)
        if self.recipe_action is not None:
            if signature==self.recipe_signature:self.recipe_failures+=1
            else:self.recipe_failures=0
            self.recipe_action=None
        sword=state['wooden_sword']<1;pick=state['wooden_pickaxe']<1
        if not sword and not pick:return None
        sticks=int(sword)+2*int(pick)
        table=self.mem.table_pos is not None or state['crafting_table']>=1
        required=self._required_planks(state)
        # Gather only the deficit, retaining the workstation and all partial inventory.
        if state['planks']+4*state['log']<required:
            self.phase='wood'
            return None
        if self.phase!='craft':
            self.phase='craft';self.phase_history.append((self.mem.ticks,'materials_ready'))
        def recipe(name):
            self.recipe_action=name;self.recipe_signature=signature
            return name
        if self.recipe_failures>=18:
            self.phase='survival';self.phase_history.append((self.mem.ticks,'recipe_retry_limit'))
            return 'look_level'
        if self.recipe_failures and self.recipe_failures%3==0:
            self.recipe_failures+=1
            return 'back' if self.recipe_failures%2==0 else 'forward_jump'
        if state['planks']<required and state['log']>=1:return recipe('craft_planks')
        if state['stick']<sticks:return recipe('craft_stick')
        if self.mem.table_pos is None:
            if state['crafting_table']<1:return recipe('craft_table')
            return recipe('place_table')
        if state['table_near']<=.5:
            off=state['table_offset']
            if off is None:return 'look_level'
            yaw=math.degrees(math.atan2(-off[0],off[2]))
            delta=(yaw-state['yaw']+180)%360-180
            if abs(delta)>20:return 'turn_right' if delta>0 else 'turn_left'
            return 'forward_jump' if state['stuck']>=3 else 'forward'
        return recipe('craft_sword' if sword else 'craft_pickaxe')

    def _food_action(self,observation,state,allowed):
        # A separate RGB classifier rejects swings outside demonstrated reach.
        action=self._policy(self.food_model,observation,state,'hunt',allowed)
        if action=='attack' and self.attack_gate is not None:
            x=torch.as_tensor(pov_array(observation),device=self.device).permute(2,0,1)[None].float()/255
            with torch.no_grad():ready=float(self.attack_gate(x).sigmoid().item())
            if ready<.7:
                return 'forward_jump' if state['stuck']>=3 else 'forward'
        return action

    def _visual_wood(self,observation,state):
        """Learned local trunk scores plus disclosed canopy/shape constraints."""
        import cv2
        im=pov_array(observation)
        rgb=im.astype(np.float32)/255
        r,g,b=rgb.transpose(2,0,1)
        green=(g>r*1.08)&(g>b*1.08)&(g>.07)
        brown=(r>g*1.06)&(g>b*1.08)&(r>.08)&(r<.82)
        x=torch.as_tensor(im,device=self.device).permute(2,0,1)[None].float()/255
        with torch.no_grad():prob=self.visual_detector(x).sigmoid()[0,0].cpu().numpy()
        # A nearby log can fill the screen or remain overhead after its base
        # breaks. Such a log need not have a visible canopy in this RGB frame.
        center=float(prob[26:30,26:30].mean())
        center_brown=float(brown[28:37,28:37].mean())
        if center>.7 and center_brown>.35:return 'chop'
        candidates=[]
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(brown.astype(np.uint8),8)
        for i in range(1,n):
            left,top,w,h,area=map(int,stats[i])
            if h<3 or area<4 or h<.8*w or top>48:continue
            cx,cy=centroids[i]
            if not 6<cx<58 or cy<14:continue
            canopy=green[max(0,top-12):max(1,top+2),max(0,left-7):min(64,left+w+7)]
            support=float(canopy.mean()) if canopy.size else 0
            if support<.07:continue
            iy=int(np.clip(cy-4,0,55));ix=int(np.clip(cx-4,0,55))
            confidence=float(prob[max(0,iy-1):min(56,iy+2),max(0,ix-1):min(56,ix+2)].mean())
            if confidence<.25:continue
            priority=confidence+.04*min(h,20)+.2*support-.04*abs(cx-32)-.01*abs(cy-32)
            candidates.append((priority,cx,cy,w,h,confidence))
        if candidates:
            _,cx,cy,w,h,confidence=max(candidates)
            if cx<26:return 'turn_left' if cx<19 else 'aim_left'
            if cx>38:return 'turn_right' if cx>45 else 'aim_right'
            if cy<28 and state['pitch']>-65:return 'look_up' if cy<19 else 'aim_up'
            if cy>36 and state['pitch']<35:return 'look_down' if cy>45 else 'aim_down'
            if w>=7 and confidence>.5:return 'chop'
            return 'forward_jump' if state['stuck']>=3 else 'forward'
        # Canopy search is a procedural fallback for trunks below the learned detector resolution.
        mask=green.copy();mask[42:]=False
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        leaves=[]
        for i in range(1,n):
            left,top,w,h,area=map(int,stats[i]);cx,cy=centroids[i]
            if area>=12 and h>=3 and 5<cx<59 and top>5:
                leaves.append((area,cx,min(40,top+h),w))
        if leaves:
            area,cx,cy,w=max(leaves)
            if cx<27:return 'turn_left' if cx<18 else 'aim_left'
            if cx>37:return 'turn_right' if cx>46 else 'aim_right'
            if state['pitch']>20:return 'look_level'
            if state['stuck']>=6 and area>60:return 'chop'
            return 'forward_jump' if state['stuck']>=3 else 'forward'
        return None


def load_skill_agent(checkpoint,device='cpu',disable_wood_learning=False):
    data=torch.load(checkpoint,map_location=device)
    from final_bc_wood.models import ActorCritic
    wood=ActorCritic(**data['wood_config']);wood.load_state_dict(data['wood_state_dict'])
    survival=ActorCritic(**data['survival_config']);survival.load_state_dict(data['survival_state_dict'])
    agent=SkillChainAgent(wood,survival,device=device,**data.get('agent_config',{}))
    agent.learned_wood_only=bool(data.get('learned_wood_only',False))
    if 'food_state_dict' in data:
        food=ActorCritic(**data['food_config']);food.load_state_dict(data['food_state_dict'])
        agent.food_model=food.to(device).eval()
    if 'attack_gate' in data:
        from final_bc_wood.food_gate import make_attack_gate
        agent.attack_gate=make_attack_gate().to(device)
        agent.attack_gate.load_state_dict(data['attack_gate']);agent.attack_gate.eval()
    if 'visual_detector' in data:
        from torch import nn
        net=nn.Sequential(nn.Conv2d(3,24,3),nn.ReLU(),nn.Conv2d(24,24,3),nn.ReLU(),nn.Conv2d(24,16,3),nn.ReLU(),nn.Conv2d(16,1,3))
        net.load_state_dict(data['visual_detector']);agent.visual_detector=net.to(device).eval()
    if 'underside_detector' in data:
        from final_bc_wood.log_patch import make_log_detector
        agent.underside_detector=make_log_detector().to(device)
        agent.underside_detector.load_state_dict(data['underside_detector']);agent.underside_detector.eval()
    if disable_wood_learning:
        # Same hierarchy, geometry, recipes and survival; only learned wood/RGB weights reset.
        torch.manual_seed(123)
        agent.wood_model=ActorCritic(**data['wood_config']).to(device).eval()
        if agent.visual_detector is not None:
            for layer in agent.visual_detector.modules():
                if hasattr(layer,'reset_parameters'):layer.reset_parameters()
        torch.manual_seed(agent.seed)
    return agent
