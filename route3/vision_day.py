"""Frozen daylight integration. Only RGB and the local controller state enter the detectors."""
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np
import torch
from explore_first import priority_controller

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'experiments/visual_sources'
WEIGHTS={
    'wood03':('33069f1358c613d2583aa213ef57b6a890e5f3e6f965c6672ecde391d43e3ef9',22),
    'hunt06':('0d1b5f7e2df2190bea0d2439e7d7160065c96cbc98f3935f29baaceaa3ceeb53',13),
    'close01':('56e3676e016ffaa28fe1b0e615a22381d97dae1360d8095b04caa62f43e6961b',29),
    'close02':('5470b2d8ca913e28d6b016b8f240a9067b553c0ced4117271b10bffab9649db3',1)}
PREY=('cow','pig','sheep','chicken')
NEAR=('lava','pumpkin','coal_ore')+PREY

def path(key):
    if key=='close02':return DATA/'close02/run01/best_tuned.pt'
    return DATA/'aliyun_a10/run01/results'/key/'best.pt'

def load(key,net,names):
    sha,epoch=WEIGHTS[key]
    f=path(key)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=sha:raise ValueError(key)
    ck=torch.load(f,map_location='cpu',weights_only=True)
    assert tuple(ck['classes'])==names and ck['epoch']==epoch
    net.load_state_dict(ck['state_dict'],strict=True)
    return net.eval().requires_grad_(False)

def overlap(a,b):
    x,y,u,v=a
    l,t,r,d=b
    i=max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
    return i/max(1,(u-x)*(v-y)+(r-l)*(d-t)-i)

@torch.inference_mode()
def boxes(net,im,names,floor):
    from yolo02_model import decode
    x=torch.from_numpy(np.ascontiguousarray(im)[None])
    result=[]
    for scale,z in enumerate(net(x)[:2]):
        z=z[0]
        y,x0=torch.where(z[...,4].sigmoid()>=floor)
        if not len(y):continue
        q=z[y,x0]
        prob,kind=q[:,5:].softmax(-1).max(-1)
        scores=q[:,4].sigmoid()*prob
        coords=decode(q,scale,torch.stack([x0,y],-1).float()).clamp(0,128)
        for i in torch.where(scores>=floor)[0].tolist():
            result.append((float(scores[i]),names[int(kind[i])],coords[i].tolist()))
    return sorted(result,reverse=True)[:24]

class Signals:
    def __init__(self,day):
        from yolo02_model import TinyYolo02,TinyYolo02Aux
        from cross04 import wolf
        self.day,self.wolf=day,wolf
        self.count=Counter()
        self.notes={}
        self.tick=-1
        self.hunt=load('hunt06',TinyYolo02Aux(),PREY+('wolf','other'))
        self.close=[]
        for key in ('close01','close02'):
            net=TinyYolo02()
            for layer in (net.small,net.large):
                layer[-1]=torch.nn.Conv2d(layer[-1].in_channels,12,1)
            self.close.append(load(key,net,NEAR))
        vision=day.vision
        assert day.wood.batch_cue is vision
        load('wood03',vision.net,('trunk',))
        vision.cut=.40
        self.look=vision.look
        vision.look=self.trunk
        self.detect=day.h.detect
        day.h.detect=day.h.agent.detector=self.verify
        self.heat=day.hunt_upgrade._heat
        day.hunt_upgrade._heat=self.heat_check

    def trunk(self,frame):
        v=self.day.vision
        fresh=not v.checked
        box=self.look(frame)
        if fresh and box:
            a,b,c,d,conf=box
            if conf<.60 and (d-b<max(10,1.12*(c-a)) or (b+d)/2>96):
                self.count['wood_reject_shape']+=1
                v.box=None
            else:self.count['wood_proposal']+=1
        return v.box

    def verify(self,im):
        det=self.detect(im)
        if self.day.phase!='hunt':return det
        agent=self.day.h.agent
        # Keep the 05 detector for search. Verify only substantial candidates.
        if not any(d['w']*d['h']>=144 and not self.wolf(d) for d in det):return det
        other=boxes(self.hunt,im,PREY+('wolf','other'),.20)
        self.count['hunt_checks']+=1
        keep=[]
        for d in det:
            if self.wolf(d) or d['w']*d['h']<144:
                keep.append(d)
                continue
            match=next((a for a in other if overlap(a[2],d['box'])>=.32),None)
            if match and match[1] in ('wolf','other') and match[0]>=.55:
                self.count['hunt_veto_'+match[1]]+=1
                if match[1]=='wolf':
                    guarded=dict(d,wolf=1.,wolf_guard=True)
                    self.day.h.check.wolves.append(guarded)
                    keep.append(guarded)
                continue
            if self.crop and overlap(self.crop,d['box'])>=.35 and self.tick-agent.hit>48:
                self.count['hunt_veto_pumpkin']+=1
                continue
            if match and match[1] in PREY:
                self.count['hunt_support']+=1
                # Never synthesize a detection or bypass the distance/attack gate.
                d=dict(d,review06=match[1],review_conf=round(match[0],3))
            elif (self.tick-agent.hit>48 and self.tick-agent.last>12
                  and d['score']<.68 and d['crop_prey']<.62):
                self.count['hunt_veto_weak']+=1
                continue
            keep.append(d)
        return keep

    def begin(self,t,im):
        self.tick=t
        self.notes={}
        self.extra_heat=False
        self.isolated_crop=False
        self.crop=None
        if self.day.phase=='mine':
            # Diagnostic only. No steering from an untested underground label.
            if t%16==0:
                self.count['ore_checks']+=1
                ore=next((d for d in boxes(self.close[0],im,NEAR,.50) if d[1]=='coal_ore'),None)
                if ore:
                    self.notes['coal_candidate']=ore
                    self.count['ore_candidates']+=1
            return
        if self.day.phase not in ('wood','explore','hunt'):return
        r,g,b=im.astype(np.int16).transpose(2,0,1)
        orange=(r>150)&(g>50)&(g<190)&(r>g+53)&(g>b+36)&(b<65)
        if orange[48:].sum()<10:return
        self.count['orange_checks']+=1
        a,b=[boxes(net,im,NEAR,.35) for net in self.close]
        for score,k,box in a:
            if k not in ('pumpkin','lava'):continue
            other=next((d for d in b if d[1]==k and overlap(d[2],box)>=.40),None)
            if not other:continue
            l,t0,u,v=map(int,box)
            if orange[t0:v,l:u].sum()<10:continue
            if k=='pumpkin':
                self.crop=box
                # Only discount a distant orange patch covered by both models.
                # Keep near ground, bright lava, mixed scenes and fire overlays.
                warm=(r>180)&(g>50)&(g<190)&(r*10>g*13)&(im[...,2]<60)
                outside=warm.copy()
                outside[max(0,t0-3):v+4,max(0,l-3):u+4]=False
                self.isolated_crop=bool(min(score,other[0])>=.65 and v<92
                    and not warm[94:].any() and not outside[48:].any()
                    and not ((r>227)&warm).any()
                    and not any(p[1]=='lava' for p in a+b))
            elif score>=.55 and other[0]>=.50 and v>=66 and l<92 and u>36:
                self.extra_heat=True
            else:continue
            self.notes[k]=[box,round(score,3),round(other[0],3)]
            self.count['confirmed_'+k]+=1

    def heat_check(self,im):
        if self.heat(im):
            if self.isolated_crop and not self.extra_heat:
                self.count['distant_pumpkin']+=1
                return False
            return True
        if self.extra_heat:
            self.count['additional_heat']+=1
            return True
        return False

def controller():
    base=priority_controller()
    class VisionDay(base):
        def __init__(self):
            super().__init__()
            self.signals=Signals(self)

        def act(self,obs,env,t,s):
            self.signals.begin(t,obs['pov'])
            a,name,row=super().act(obs,env,t,s)
            if self.signals.notes and (row is not None or t%16==0):
                row=dict(row or {},visual=self.signals.notes)
            return a,name,row

        def summary(self,t,s):
            info=super().summary(t,s)
            info.update(trunk_sha=WEIGHTS['wood03'][0],visual_counts=dict(self.signals.count),
                        visual_models=WEIGHTS,course_training_maps=[47,307])
            return info
    return VisionDay
