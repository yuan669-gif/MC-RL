"""Experimental runtime filters. Only current RGB and standard motion estimates."""
from collections import deque
import math
import numpy as np
import torch
from torch import nn


class GroundNet(nn.Module):
    """Look below the horizon along the path. Side pits are not a stop label."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.ReLU(),
            nn.Conv2d(12,20,3,2,1),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(216,32),nn.ReLU(),
            nn.Dropout(.15),nn.Linear(32,1))

    def forward(self,x):
        roi = x[:,48:124,30:98].permute(0,3,1,2).float()/127.5-1.
        return self.net(roi).flatten()


class TargetCheck:
    """Track angular continuity, allowing the target to move and change class."""
    def __init__(self):
        self.peaks = deque(maxlen=3)
        self.pan = deque(maxlen=6)

    def update(self,r):
        tick = r['tick']
        if r.get('suppressed') or r.get('timeout') or r['action'] in ('retreat','avoid','equip','stop'):
            self.__init__()
            return True,False
        if not r['seen']:
            return True,False
        u,v = r['native_xy']
        if u<0:
            return False,False
        # Match the angular projection used by the pursuit controller.
        yaw = r['yaw']+math.degrees(math.atan((u/128-.5)*4.29))
        pitch = r['pitch']+math.degrees(math.atan((v/128-.5)*4.29))
        matches = [p for p in self.peaks if 0<tick-p[0]<=8 and
                   abs((yaw-p[1]+180)%360-180)<26 and abs(pitch-p[2])<24]
        # At close range, a turn can switch the peak from one end of the
        # body to the other. Keep a second independent near-range vote.
        near = r.get('ready',False) and r.get('far',1.)<.1
        close_track = (near and r.get('confirmed',False) and
                       any(0<tick-p[0]<=8 and p[3] for p in self.peaks))
        self.peaks.append((tick,yaw,pitch,near))
        self.pan.append((tick,r['xyz'],u-64,v-64,r['action']))
        # Reject oscillation only when stationary, making no interaction and
        # seeing repeated large sign changes across the screen centre.
        loop = False
        if len(self.pan)==6 and tick-self.pan[0][0]==20 and all(
            p[4] in ('aim','align_body','wait','coast') and
            math.dist(r['xyz'],p[1])<.18 for p in self.pan):
            for axis in (2,3):
                vals = [p[axis] for p in self.pan]
                if sum(a*b<0 and abs(a-b)>=22 for a,b in zip(vals,vals[1:]))>=4:
                    loop = True
        return bool(matches or close_track),loop


class MotionGuard:
    """Wrap a field tracker. Trigger an observation-only turn before walking off an edge."""
    def __init__(self,agent,model,cutoff):
        self.agent = agent
        self.model = model.eval()
        self.drop_cutoff = cutoff
        self.target = TargetCheck()
        self.turns = 0
        self.rgb,self.cutoff = agent.rgb,agent.cutoff

    @torch.inference_mode()
    def choose(self,obs,tick):
        tracker = self.agent.tracker
        last = tracker.last_try,tracker.last_attempt_pos,tracker.repeats
        row,motion = self.agent.choose(obs,tick)
        stable,loop = self.target.update(row)
        row['coherent'],row['oscillating'] = stable,loop
        act = row['action']
        if act in ('retreat','avoid','stop','equip'):
            self.turns = 0
            return row,motion
        if motion.get('forward') and not self.turns:
            im = torch.as_tensor(np.ascontiguousarray(obs['pov'])[None])
            risk = float(self.model(im).sigmoid()[0])
            row['drop_score'] = risk
            if risk>=self.drop_cutoff:
                self.turns = 3
                row['drop_veto'] = True
        if loop:
            self.turns = max(self.turns,3)
        if self.turns:
            self.turns -= 1
            tracker.last_move = tracker.last_pos = None
            tracker.recent.clear()
            tracker.history.clear()
            tracker.last_pale = tracker.last_seen = tracker.far_lock = tracker.last_try = -1000
            tracker.sightings.clear()
            tracker.patch_heading = tracker.heading = None
            tracker.scan.clear()
            tracker.repeats = 0
            tracker.last_attempt_pos = None
            tracker.origin = None
            tracker.idle.start = None
            self.target = TargetCheck()
            row['vetoed'] = act
            row['action'] = 'guard_turn'
            return row,dict(camera=np.array([np.clip(12-row['pitch'],-15,15),30],np.float32)/4)
        if not stable and (act=='attempt' or (act in ('approach','align_body') and motion.get('forward'))):
            if act=='attempt':
                tracker.last_try,tracker.last_attempt_pos,tracker.repeats = last
            tracker.last_move = tracker.last_pos = None
            row['vetoed'] = act
            row['action'] = 'verify'
            return row,dict(camera=motion.get('camera',np.zeros(2,np.float32)))
        return row,motion
