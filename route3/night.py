"""Standard-observation shaft and night control; no teacher data."""
import hashlib
import json
from shelter_memory import DATA,adjust
import math
from collections import Counter,deque
import cv2
import numpy as np
import torch
from mc_rl.features import EpisodeMemory,snapshot,vectorize
from mc_rl.tasks import TASK_INDEX
from mc_rl.macros import MACROS,MACRO_INDEX,action_mask,expand
from survive_day.wrappers import action_for_repeat
from legacy import WEIGHTS,load_frozen

REPEAT=8

class Night:
    def __init__(self,mode='dapg'):
        self.mode=mode
        path=None if mode=='rules' else WEIGHTS[mode]
        # Loading a CNN initializes its layers before restoring weights. Keep
        # that RNG draw isolated from the common daytime policy in each arm.
        with torch.random.fork_rng(devices=[]):
            self.policy=load_frozen(path)[0] if path else None
        self.weight_sha=hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        self.placements=[]
        self.mem=EpisodeMemory()
        self.queue=deque()
        self.anchor=self.seal_request=self.confirmed=self.stay=None
        self.depth=0
        self.max_depth=0
        self.last_progress=0
        self.attempts=self.pauses=self.seal_tries=0
        self.choices=Counter()
        self.forced=Counter()
        self.closed_ticks=0
        self.peak_stay=0
        self.since=None
        self.adaptive=False
        self.fusion=True
        self.cases=None
        self.imitation=None
        self.raw=Counter()
        self.lit=False
        self.torch_request=None
        self.torch_actions=Counter()
        self.torch_times={}
        self.retry_after=0
        self.wall_tries=0

    def observe(self,t,s):
        if self.since is None:self.since=self.last_progress=t
        if self.anchor:
            x,y,z=self.anchor
            self.depth=y-s['y'] if math.hypot(x-s['x'],z-s['z'])<=1.5 else 0
            if self.depth>self.max_depth+.2:
                self.max_depth=self.depth
                self.last_progress=t
        if self.seal_request:
            when,item,count=self.seal_request
            if s[item]<count:
                self.placements[-1].update(consumed=t,after=s[item],sky=s['sky'])
                self.mem.sealed+=1
                self.seal_request=None
            elif t-when>REPEAT:
                self.placements[-1]['timeout']=t
                self.seal_request=None
        if self.mem.sealed and self.depth>=2 and s['sky']<.5 and s['air']>=300:
            if self.confirmed is None:self.confirmed=t
            self.closed_ticks+=1
            self.peak_stay=max(self.peak_stay,self.closed_ticks)
            if self.closed_ticks>=400 and self.stay is None:self.stay=t
        else:self.closed_ticks=0

    @torch.no_grad()
    def decide(self,obs,s,t):
        self.mem.ticks=t-self.since
        self.mem.observe(snapshot(obs,self.mem))
        state=snapshot(obs,self.mem)
        blocks=s['dirt']+s['cobblestone']
        can_seal=self.depth>=2 and blocks>=1
        can_dig=self.depth<3 and self.depth>=0 and t-self.last_progress<320
        # The first choice is the deterministic ablation policy.
        options=[]
        if can_seal and self.depth>=3:options.append('seal_above')
        if can_dig:
            if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':options.append('equip_pickaxe')
            if s['hand']!='wooden_sword':options.append('dig_down')
        if can_seal and 'seal_above' not in options:options.append('seal_above')
        if not options:
            if s['hand']=='wooden_sword' and can_dig:return 'empty_hand',{}
            if self.adaptive and self.depth>=1 and not blocks and self.wall_tries<4:
                if s['hand']=='wooden_sword':return 'empty_hand',{}
                self.wall_tries+=1
                return 'wall_material',dict(reason='no_roof_block',wall=self.wall_tries)
            if not self.adaptive and self.depth<1 and t-self.last_progress>=320 and self.attempts<3:
                self.anchor=None
                self.last_progress=t
                self.attempts+=1
                self.max_depth=0
                return 'forward_jump',dict(reason='blocked_ground')
            return 'sneak',dict(reason='no_safe_action')
        if self.adaptive and t<self.retry_after:
            return 'sneak',dict(reason='wait_after_failed_faces')
        if not self.adaptive and self.seal_tries>=12 and self.seal_tries%12==0:
            self.seal_tries+=1
            return 'sneak',dict(reason='seal_retry')
        if self.pauses<2:options.append('sneak')
        allowed=action_mask(state)
        options=[x for x in options if allowed[MACRO_INDEX[x]]]
        if not options:return 'sneak',dict(reason='mask')
        name=options[0]
        meta=dict(allowed=options,rule=name)
        if self.policy is not None and len(options)>1:
            mask=np.zeros(len(MACROS),dtype=bool)
            for a in options:mask[MACRO_INDEX[a]]=True
            rgb=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            vec=vectorize(state,TASK_INDEX['shelter'])
            inputs=dict(vec=torch.from_numpy(vec[None]),pov=torch.from_numpy(rgb[None]),
                        mask=torch.from_numpy(mask[None]))
            logits,_=self.policy(inputs)
            raw=name=MACROS[int(logits.argmax())]
            self.raw[raw]+=1
            if self.adaptive and self.fusion and self.mode=='dapg':
                if self.cases is None:self.cases=json.loads(DATA.read_text())
                scores={x:float(logits[0,MACRO_INDEX[x]]) for x in options}
                bc=None
                if self.depth>=3 and 'seal_above' in options:
                    if self.imitation is None:
                        with torch.random.fork_rng(devices=[]):
                            self.imitation=load_frozen(WEIGHTS['bc'])[0]
                    other,_=self.imitation(inputs)
                    bc={x:float(other[0,MACRO_INDEX[x]]) for x in options}
                    meta['bc']=max(bc,key=bc.get)
                corrected=adjust(scores,self.depth,self.cases,bc)
                name=max(corrected,key=corrected.get)
                meta.update(raw_dapg=raw,prior_used=corrected is not scores,
                            raw_confidence=float(logits.softmax(-1).max()))
                meta['dapg']=raw
                meta['combined']=name
                meta['confidence']=float(torch.tensor(list(corrected.values())).softmax(0).max())
            else:
                meta[self.mode]=name
                meta['confidence']=float(logits.softmax(-1).max())
            self.choices[name]+=1
        else:self.forced[name]+=1
        self.pauses=self.pauses+1 if name=='sneak' else 0
        return name,meta

    def interrupt(self):
        self.queue.clear()

    def lighting(self,s,t,a):
        # Never touch the roof queue during an outstanding placement.
        if self.lit or self.seal_request or t>=12000 or s['life']<=10:return
        if self.torch_request:
            when,item,count=self.torch_request
            if s['torch']>count and item=='craft_torch':
                self.torch_times['torch']=t
            elif s['torch']<count and item=='place_torch':
                self.torch_times['placed']=t
                self.lit=True
            elif t-when<8:
                a.update(sneak=1)
                return a,item,dict(waiting=True)
            self.torch_request=None
            return
        if s['coal'] and s['stick'] and not s['torch'] and self.torch_actions['craft_torch']<2:
            name='craft_torch'
            a.update(craft='torch',sneak=1)
        elif (s['torch'] and self.closed_ticks and self.torch_actions['place_torch']<3
              and t<11999):
            if abs(s['pitch']-60)>3:
                if self.torch_actions['aim']>=10:return
                a.update(camera=np.array([np.clip(60-s['pitch'],-30,30),0],'f'),sneak=1)
                self.torch_actions['aim']+=1
                return a,'aim_light',{}
            name='place_torch'
            a.update(place='torch',sneak=1)
        else:return
        self.torch_request=t,name,s['torch']
        self.torch_actions[name]+=1
        return a,name,dict(torch_before=s['torch'])

    def act(self,obs,env,t,s):
        self.observe(t,s)
        action=env.action_space.no_op()
        if s['air']<300:
            self.queue.clear()
            action.update(jump=1,forward=1)
            return action,'surface',{} if t%8==0 else None
        if self.adaptive and not self.queue:
            light=self.lighting(s,t,action)
            if light:return light
        if self.closed_ticks or self.seal_request:
            self.queue.clear()
            action['sneak']=1
            # One placement command followed by sneak-only ticks. Preserve the
            # originating macro label through the rest of its repeat window so
            # Observer can attribute the actual inventory decrease, if any.
            if self.seal_request and t-self.seal_request[0]<REPEAT:
                return action,'seal_above',dict(waiting_for=self.seal_request[1],physical='sneak')
            log=t%400==0 or t==self.confirmed or t==self.stay
            return action,'sneak',dict(closed=self.closed_ticks) if log else None
        if self.depth>=3 and self.queue and self.queue[0][0]=='dig_down':
            self.queue.clear()
        if self.queue and self.queue[0][0]=='wall_material' and (s['dirt'] or s['cobblestone']):
            self.queue.clear()
        detail=None
        if not self.queue:
            name,detail=self.decide(obs,s,t)
            detail['depth']=self.depth
            if name=='dig_down' and self.anchor is None:
                self.anchor=tuple(s[k] for k in 'xyz')
            if name=='seal_above':self.seal_tries+=1
            if name=='wall_material':
                # Look into a different side wall on each bounded attempt,
                # without moving the original shaft anchor or digging deeper.
                pitch=66 if self.depth<2 else 20
                cam=np.array([(pitch-s['pitch'])/REPEAT,90/REPEAT],'f')
                steps=[dict(sneak=1,camera=cam)]+[dict(attack=1,sneak=1)]*4+[dict(sneak=1)]
            else:
                steps=[dict(equip='air')] if name=='empty_hand' else expand(name,s,REPEAT)
            if self.adaptive and name=='dig_down':
                # The full eight-tick centering move can drift across the
                # next tile each time. Recheck before another lateral move.
                if self.depth>=1:
                    steps=[step for step in steps if step.get('attack')]
            if self.adaptive and name=='seal_above':
                # In a wider shaft, look less steeply after trying four walls.
                pitch=(-70,-53,-42)[((self.seal_tries-1)//4)%3]
                steps[0]['camera'][0]=(pitch-s['pitch'])/REPEAT
                if self.seal_tries%12==0:self.retry_after=t+440
                detail['aim_pitch']=pitch
            for step in steps:
                for i in range(REPEAT):
                    if self.adaptive and name=='dig_down' and step.get('forward') and i>=5:
                        self.queue.append((name,dict(sneak=1)))
                    else:self.queue.append((name,action_for_repeat(step,i==0)))
        name,keys=self.queue.popleft()
        action.update(keys)
        if name=='dig_down' and s['hand']=='wooden_sword':
            action.update(attack=0,equip='air')
            self.queue.clear()
        if name=='seal_above' and keys.get('place') in ('dirt','cobblestone'):
            item=keys['place']
            self.seal_request=(t,item,s[item])
            self.placements.append(dict(requested=t,item=item,before=s[item]))
            detail=dict(detail or {},place=item,before=s[item])
        return action,name,detail

    def summary(self):
        return dict(start=self.since,depth=self.max_depth,confirmed=self.confirmed,stay400=self.stay,
                    longest_stay=self.peak_stay,seal_attempts=self.seal_tries,
                    mode=self.mode,weight_sha=self.weight_sha,placements=self.placements,
                    raw_actions=dict(self.raw),adaptive=self.adaptive,lighting=self.torch_times,
                    fusion=self.adaptive and self.fusion and self.mode=='dapg',
                    wall_tries=self.wall_tries,light_actions=dict(self.torch_actions),
                    bc_sha=hashlib.sha256(WEIGHTS['bc'].read_bytes()).hexdigest() if self.imitation else None,
                    cases_sha=hashlib.sha256(DATA.read_bytes()).hexdigest() if self.cases else None,
                    policy_actions=dict(self.choices),rule_actions=dict(self.forced),
                    dapg_actions=dict(self.raw) if self.mode=='dapg' else {})
