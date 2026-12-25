"""Standard-observation hierarchy: learned wood navigation, explicit recipes, learned survival.
Recipe rules are disclosed; they are not claimed as learned skills.
"""
import math
import numpy as np
import torch
from mc_rl.agents import MacroAgent
from mc_rl.features import vectorize, pov_array, MEAT_ITEMS
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.tasks import TASK_INDEX

class SkillChainAgent(MacroAgent):
    def __init__(self,wood_model,survival_model,device='cpu',seed=0,wood_deadline=10000):
        self.wood_model=wood_model.to(device).eval()
        self.survival_model=survival_model.to(device).eval()
        self.device=device;self.seed=seed;self.wood_deadline=wood_deadline
        self.deterministic=False
        self.visual_detector=None
        self.food_model=None
        self.attack_gate=None
        super().__init__('survive_day')
    def reset(self):
        super().reset();torch.manual_seed(self.seed)
        self.phase='wood';self.collected_logs=0;self.last_log=0
        self.place_attempts=0;self.tool_attempts=0;self.wood_decisions=0
        self.phase_history=[]
        self.last_gain_tick=0;self.chop_without_gain=0
        self.camera_streak=0;self.walk_commit=0
        self.eating=False
        self.food_start=None;self.food_turns=0
        self.food_finished=False;self.food_resume='wood'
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
        gain=max(0,state['log']-self.last_log)
        self.collected_logs+=gain
        if gain:self.last_gain_tick=self.mem.ticks;self.chop_without_gain=0
        self.last_log=state['log']
        if state['air']<100:
            return 'forward_jump'
        if state['food']>=20 or state['meat']<1:self.eating=False
        if state['food']<=16 or (state['life']<18 and state['food']<20):
            self.eating=state['meat']>=1
        if self.eating:
            if state['hand'] not in MEAT_ITEMS or state.get(state['hand'],0)<1:
                return 'equip_meat'
            return 'eat'
        if self.phase not in ('survival','food') and (state['wooden_sword']>=1 and state['wooden_pickaxe']>=1):
            self.phase='survival';self.phase_history.append((self.mem.ticks,'tools_complete'))
        if (self.mem.ticks>=self.wood_deadline or state['life']<8) and self.phase!='food':
            self.phase='survival'
        # Reserve daylight for food as soon as the sword is ready.
        if (self.food_model is not None and not self.food_finished and self.phase!='food'
                and self.mem.ticks<9000 and state['life']>=12 and state['air']>=290
                and state['wooden_sword']>=1):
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
            return self._policy(self.survival_model,observation,state,'survive_day')
        # At least 3 logs give 12 planks: table4, sticks2, sword2, pickaxe3.
        sword_missing=state['wooden_sword']<1
        pick_missing=state['wooden_pickaxe']<1
        sticks_needed=int(sword_missing)+2*int(pick_missing)
        table_needed=self.mem.table_pos is None and state['crafting_table']<1
        planks_needed=2*int(sword_missing)+3*int(pick_missing)+4*int(table_needed)
        if state['stick']<sticks_needed:planks_needed+=2
        first_sword_budget=8 if state['stick']<1 else 6
        if not table_needed:first_sword_budget-=4
        ready_budget=min(planks_needed,first_sword_budget) if sword_missing else planks_needed
        if self.phase=='wood' and state['planks']+4*state['log']>=ready_budget:
            self.phase='craft';self.phase_history.append((self.mem.ticks,'three_logs'))
        if self.phase=='craft':
            if state['planks']<planks_needed and state['log']>=1:return 'craft_planks'
            if state['stick']<sticks_needed and state['planks']>=2:return 'craft_stick'
            if self.mem.table_pos is None:
                if state['crafting_table']<1 and state['planks']>=4:return 'craft_table'
                if state['crafting_table']>=1:
                    self.place_attempts+=1
                    if self.place_attempts%4==0:return 'back'
                    if self.place_attempts%4==3:return 'turn_right_big'
                    return 'place_table'
            if self.mem.table_pos is not None:
                if state['table_near']<=.5:
                    off=state['table_offset'];yaw=math.degrees(math.atan2(-off[0],off[2]))
                    delta=(yaw-state['yaw']+180)%360-180
                    if abs(delta)>20:return 'turn_right' if delta>0 else 'turn_left'
                    return 'forward_jump'
                self.tool_attempts+=1
                if self.tool_attempts%4==0:return 'back'
                if self.tool_attempts%4==3:return 'forward'
                if state['wooden_sword']<1 and state['planks']>=2 and state['stick']>=1:return 'craft_sword'
                if state['wooden_pickaxe']<1 and state['planks']>=3 and state['stick']>=2:return 'craft_pickaxe'
            # Missing inventory after failed/extra crafting: gather more with the visual skill.
            self.phase='wood'
        self.wood_decisions+=1
        if self.walk_commit>0:
            self.walk_commit-=1
            return 'forward_jump' if state['stuck']>=3 else 'forward'
        if self.visual_detector is not None:
            guided=self._visual_wood(observation,state)
            if guided is not None:
                if guided.startswith(('turn_','aim_','look_')):
                    self.camera_streak+=1
                    if self.camera_streak>=10:
                        self.camera_streak=0;self.walk_commit=3
                        return 'forward'
                else:self.camera_streak=0
                if guided=='chop':
                    self.chop_without_gain+=1
                    if self.chop_without_gain%4==0:return 'forward'
                return guided
        allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big',
                 'turn_right_big','look_up','look_down','look_level','chop','attack'}
        if state['pitch']>25:allowed.discard('look_down')
        if state['pitch']<-40:allowed.discard('look_up')
        action=self._policy(self.wood_model,observation,state,'wood',allowed)
        if action in ('chop','attack'):
            self.chop_without_gain+=1
            if self.chop_without_gain>2:
                if self.wood_decisions%16==0:return 'turn_right_big'
                return 'forward_jump' if state['stuck']>=3 else 'forward'
        return action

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
            if cx<28:return 'turn_left' if cx<19 else 'aim_left'
            if cx>36:return 'turn_right' if cx>45 else 'aim_right'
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
    from mc_rl.models import ActorCritic
    wood=ActorCritic(**data['wood_config']);wood.load_state_dict(data['wood_state_dict'])
    survival=ActorCritic(**data['survival_config']);survival.load_state_dict(data['survival_state_dict'])
    agent=SkillChainAgent(wood,survival,device=device,**data.get('agent_config',{}))
    if 'food_state_dict' in data:
        food=ActorCritic(**data['food_config']);food.load_state_dict(data['food_state_dict'])
        agent.food_model=food.to(device).eval()
    if 'attack_gate' in data:
        from mc_rl.food_gate import make_attack_gate
        agent.attack_gate=make_attack_gate().to(device)
        agent.attack_gate.load_state_dict(data['attack_gate']);agent.attack_gate.eval()
    if 'visual_detector' in data:
        from torch import nn
        net=nn.Sequential(nn.Conv2d(3,24,3),nn.ReLU(),nn.Conv2d(24,24,3),nn.ReLU(),nn.Conv2d(24,16,3),nn.ReLU(),nn.Conv2d(16,1,3))
        net.load_state_dict(data['visual_detector']);agent.visual_detector=net.to(device).eval()
    if disable_wood_learning:
        # Same hierarchy, geometry, recipes and survival; only learned wood/RGB weights reset.
        torch.manual_seed(123)
        agent.wood_model=ActorCritic(**data['wood_config']).to(device).eval()
        if agent.visual_detector is not None:
            for layer in agent.visual_detector.modules():
                if hasattr(layer,'reset_parameters'):layer.reset_parameters()
        torch.manual_seed(agent.seed)
    return agent
