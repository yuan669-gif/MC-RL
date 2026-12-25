"""Own lightweight temporal hunting design; inference uses standard observations only."""
from collections import deque
import numpy as np
import torch
from torch import nn
from mc_rl.models import PovEncoder
from mc_rl.features import pov_array, vectorize
from mc_rl.tasks import TASK_INDEX
from mc_rl.skill_chain import SkillChainAgent, load_skill_agent
ACTIONS=('forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','attack')
PHASES=('search','approach','attack','pickup')
class HuntNet(nn.Module):
    def __init__(self,vec_dim,hidden=128,vec_mask=None):
        super().__init__();self.vec_dim=vec_dim;self.hidden=hidden;self.vec_mask=vec_mask
        self.rgb=PovEncoder(128);self.vec=nn.Sequential(nn.Linear(vec_dim,32),nn.Tanh())
        self.memory=nn.GRU(160,hidden,batch_first=True)
        self.action=nn.Linear(hidden,len(ACTIONS));self.phase=nn.Linear(hidden,4);self.ready=nn.Linear(hidden,1)
    def forward(self,pov,vec):
        b,t=pov.shape[:2]
        if self.vec_mask is not None:vec=vec*torch.as_tensor(self.vec_mask,device=vec.device)
        x=torch.cat((self.rgb(pov.reshape(-1,*pov.shape[2:])),self.vec(vec.reshape(b*t,-1))),-1).reshape(b,t,-1)
        h,_=self.memory(x);h=h[:,-1]
        return self.action(h),self.phase(h),self.ready(h).squeeze(-1)
    def config(self):return dict(vec_dim=self.vec_dim,hidden=self.hidden,vec_mask=self.vec_mask)
class HuntingAgent(SkillChainAgent):
    def reset(self):
        super().reset()
        from mc_rl.hunt_tracking import HuntTracker
        self.hunt_tracker=HuntTracker();self.hunt_search_count=0
        from mc_rl.hunt_guard import HuntEvidenceGuard
        self.hunt_guard=HuntEvidenceGuard();self.hunt_visible_probability=None
        self.hunt_frames=deque(maxlen=8);self.hunt_vectors=deque(maxlen=8)
        self.hunt_camera_run=0;self.hunt_stage='search';self.hunt_candidate=None;self.hunt_candidate_count=0;self.hunt_events=[];self.hunt_previous_meat=None;self.hunt_last_tick=None
    def choose(self,observation,state):
        # Safety also covers the parent hierarchy's bounded-turn fallback.
        if getattr(self,'tracking_enabled',False):self.food_turns=0
        action=super().choose(observation,state)
        return self._movement_safety(action,observation,state) if self.phase=='food' else action
    def _food_action(self,observation,state,allowed):
        # Never infer successful hunting from disappearance or number of swings.
        if self.hunt_previous_meat is not None and state['meat']>self.hunt_previous_meat:
            self.hunt_events.append(dict(tick=self.mem.ticks,event='meat_acquired',gain=state['meat']-self.hunt_previous_meat))
            self.hunt_tracker.reset()
        self.hunt_previous_meat=state['meat']
        if self.hunt_last_tick is not None and self.mem.ticks-self.hunt_last_tick>80:
            self.hunt_frames.clear();self.hunt_vectors.clear();self.hunt_tracker.reset();self.hunt_guard.reset()
        self.hunt_last_tick=self.mem.ticks
        self.hunt_frames.append(pov_array(observation));self.hunt_vectors.append(vectorize(state,TASK_INDEX['hunt'])[:self.hunt_net.vec_dim])
        frames=list(self.hunt_frames);vectors=list(self.hunt_vectors)
        while len(frames)<8:frames.insert(0,frames[0]);vectors.insert(0,vectors[0])
        with torch.no_grad():
            logits,phase,ready=self.hunt_net(torch.as_tensor(np.stack(frames)[None],device=self.device),torch.as_tensor(np.stack(vectors)[None],device=self.device))
        if getattr(self,'hunt_ready_net',None) is not None:
            with torch.no_grad():
                _,evidence_phase,ready=self.hunt_ready_net(torch.as_tensor(np.stack(frames)[None],device=self.device),torch.as_tensor(np.stack(vectors)[None],device=self.device))
                if getattr(self,'evidence_guard_enabled',False):self.hunt_visible_probability=float(evidence_phase[0,1].sigmoid().item())
        candidate=PHASES[int(phase.argmax(-1))]
        self.hunt_candidate_count=self.hunt_candidate_count+1 if candidate==self.hunt_candidate else 1
        self.hunt_candidate=candidate
        if candidate=='attack' or self.hunt_candidate_count>=2:self.hunt_stage=candidate
        scores=logits[0].cpu().numpy()
        if getattr(self,'simplified_approach',False):
            from mc_rl.hunt_approach import APPROACH_IDS
            for i in range(len(ACTIONS)):
                if i not in APPROACH_IDS:scores[i]=-1e9
        for i,name in enumerate(ACTIONS):
            if name not in allowed or (name=='attack' and ready.sigmoid().item()<self.hunt_threshold):
                scores[i]=-1e9
        if self.hunt_stage=='search':
            # Bounded scan, then advance; inherited water/stall safety still applies.
            action='turn_right' if self.hunt_camera_run<4 else 'forward_jump'
        else:action=ACTIONS[int(scores.argmax())]
        if self.hunt_camera_run>=6 and action.startswith(('turn_','look_')):action='forward'
        self.hunt_camera_run=self.hunt_camera_run+1 if action.startswith(('turn_','look_')) else 0
        if getattr(self,'simplified_approach',False):
            if ready.sigmoid().item()>=self.hunt_threshold and 'attack' in allowed:action='attack'
            elif action=='forward' and state.get('stuck',0)>=3 and 'forward_jump' in allowed:action='forward_jump'
        if getattr(self,'tracking_enabled',False):
            recovery=self.hunt_tracker.action(pov_array(observation),state,self.mem.ticks)
            if action=='attack':
                if not getattr(self,'evidence_guard_enabled',False):self.hunt_tracker.arm(pov_array(observation),state,self.mem.ticks)
            elif recovery is not None:
                action=recovery;self.hunt_stage='approach';self.hunt_camera_run=0
            elif self.hunt_stage=='search':
                # Scan a full circle before a single advance; avoid four-turn walking loops.
                self.hunt_search_count+=1
                action='turn_right' if self.hunt_search_count%25 else 'forward'
        if getattr(self,'evidence_guard_enabled',False):
            action=self.hunt_guard.decide(action,self.hunt_visible_probability is not None and self.hunt_visible_probability>=self.hunt_visibility_threshold,float(ready.sigmoid().item())>=self.hunt_threshold,self.mem.ticks,self.hunt_tracker,state['pitch'])
            if action=='attack':self.hunt_tracker.arm(pov_array(observation),state,self.mem.ticks)
        if action=='attack':self.hunt_stage='attack'
        self.hunt_proposal=action;self.hunt_ready_probability=float(ready.sigmoid().item())
        safe_action=self._movement_safety(action,observation,state)
        self.hunt_safety_override=safe_action!=action
        return safe_action
def load_hunting_agent(path,base,device='cpu'):
    frozen=load_skill_agent(base,device=device)
    frozen.__class__=HuntingAgent;frozen.reset()
    data=torch.load(path,map_location=device)
    frozen.hunt_net=HuntNet(**data['config']).to(device).eval();frozen.hunt_net.load_state_dict(data['state_dict'])
    threshold=data.get('attack_threshold')
    if threshold is None or not 0<=threshold<=1:raise ValueError('Hunting checkpoint has no validated attack threshold')
    frozen.hunt_threshold=threshold
    frozen.simplified_approach=data.get('simplified_approach',False)
    frozen.tracking_enabled=data.get('tracking_enabled',False)
    frozen.evidence_guard_enabled=data.get('evidence_guard_enabled',False)
    frozen.hunt_visibility_threshold=data.get('visibility_threshold',.8)
    if frozen.evidence_guard_enabled and 'ready_state_dict' not in data:raise ValueError('Evidence guard requires a validated visual evidence model')
    if 'ready_state_dict' in data:
        frozen.hunt_ready_net=HuntNet(**data['ready_config']).to(device).eval();frozen.hunt_ready_net.load_state_dict(data['ready_state_dict'])
    frozen.food_model=frozen.hunt_net # existing hierarchy activates dedicated food stage
    return frozen
