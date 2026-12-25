"""Local two-column descent, then level mining. No map or waypoint lookup."""
import math
import numpy as np
from home_shaft import turn


class LocalShaft:
    local_only=True

    def __init__(self,home,t):
        self.home=home  # diagnostics only
        self.mode='seam'
        self.base=self.center=self.prev=None
        self.arm=self.side=self.depth=self.swings=self.failures=self.still=0
        self.since=self.layer_tick=t
        self.pick=False
        self.report=dict(home=home,turns=[],layers=[],branches=[])
        self.branch_steps=0

    def back_to_shaft(self,t,why):
        self.report['branches'][-1].update(steps=self.branch_steps,reason=why)
        self.mode='branch_return'
        self.since=t
        return 'mine_brake',dict(sneak=1)

    def rotate(self,t,why):
        if self.depth<12:return self.back_to_shaft(t,why)
        self.failures+=1
        self.arm=(self.arm+1)%4
        self.report['turns'].append([t,why,90*self.arm])
        self.mode='head'
        self.swings=0
        self.since=t
        return ('stop_blocked' if self.failures>=4 else 'turn_mine'),dict(sneak=1)

    def choose(self,t,s,frame):
        wait=dict(sneak=1)
        pos=s['x'],s['z']
        y=s['y']
        xyz=(*pos,y)
        stable=self.prev is not None and math.dist(xyz,self.prev)<.01 and abs(y-round(y))<.02
        self.still=self.still+1 if stable else 0
        self.prev=xyz
        if s['air']<300:return 'stop_flood',dict(jump=1)
        def walk(goal):
            yaw=math.degrees(math.atan2(pos[0]-goal[0],goal[1]-pos[1]))
            cam=turn(s,yaw,20)
            return 'mine_walk',dict(camera=cam,forward=int(abs(cam[1])<12),sneak=1)
        if self.mode=='seam':
            if t-self.since>150:return 'stop_no_seam',wait
            if self.center is None:
                if self.still<2:return 'mine_brake',wait
                # Straddle one boundary and keep clear of the other two.
                self.axis=min(range(2),key=lambda j:abs(pos[j]-round(pos[j])))
                self.center=tuple(round(v) if j==self.axis else math.floor(v)+.5
                                  for j,v in enumerate(pos))
                self.arm=3 if self.axis==0 else 0
            if math.dist(pos,self.center)>.14:return walk(self.center)
            if self.still<3:return 'mine_brake',wait
            self.base=round(y)
            self.mode='shaft'
            self.layer_tick=t
            self.report.update(drill=t,entry=[s[k] for k in 'xyz'])
        drop=self.base-y
        if drop>self.depth+1.05:return 'stop_cave_drop',wait
        if self.mode=='shaft':
            if math.dist(pos,self.center)>.19:return 'stop_drift',wait
            if t-self.layer_tick>180:return 'stop_layer_timeout',wait
            if self.still<2:return 'shaft_settle',wait
            if round(drop)>self.depth:
                self.depth=round(drop)
                self.report['layers'].append([t,self.depth])
                self.swings=self.side=0
                self.layer_tick=t
            if self.depth in (6,9,12) and (not self.report['branches'] or
                    self.report['branches'][-1]['depth']!=self.depth):
                self.arm=(3 if self.axis==0 else 0)+(2 if self.depth==9 else 0)
                self.arm%=4
                self.branch_steps=0
                self.report['branches'].append(dict(depth=self.depth,start=t,yaw=90*self.arm))
                self.mode='head'
                self.since=t
                self.pick=True
            else:
                yaw=90*self.arm+180*self.side
                cam=turn(s,yaw,72)
                if max(abs(cam))>1:return 'shaft_aim',dict(camera=cam,**wait)
                patch=frame[54:74,54:74].astype('f')
                if ((np.ptp(patch,axis=2)<7)&(patch[:,:,1]>14)).mean()>.55 and patch[:,:,1].std()>3:
                    self.pick=True
                if not self.pick and s['hand'] not in ('none','air',''):
                    if t-self.layer_tick>32:self.pick=True
                    else:return 'empty_hand',dict(equip='air',**wait)
                if self.pick and s['hand']!='wooden_pickaxe':
                    return 'equip_pickaxe',dict(equip='wooden_pickaxe',**wait)
                self.swings+=1
                # Switching face resets break progress. Allow for the pick's
                # initial delay and stop immediately on a change in height.
                if self.swings>=(36 if self.pick else 24):
                    self.swings=0
                    self.side=1-self.side
                    if self.side==0:self.pick=True
                return 'shaft_dig',dict(attack=1,**wait)
        if abs(drop-self.depth)>.15:return 'stop_level_change',wait
        if s['hand']!='wooden_pickaxe':return 'equip_pickaxe',dict(equip='wooden_pickaxe',**wait)
        if self.mode=='branch_return':
            if t-self.since>120:return 'stop_branch_blocked',wait
            if math.dist(pos,self.center)>.11:return walk(self.center)
            if self.still<3:return 'mine_brake',wait
            self.report['branches'][-1]['returned']=t
            self.mode='shaft'
            self.arm=3 if self.axis==0 else 0
            self.swings=self.side=0
            self.layer_tick=t
            return 'mine_brake',wait
        if self.mode=='retreat':
            if math.dist(pos,self.anchor)<.12:return self.rotate(t,'no_passage')
            if t-self.since>48:return 'stop_retreat',wait
            return walk(self.anchor)
        if self.mode=='move':
            if math.dist(pos,self.goal)<.12:
                self.branch_steps+=1
                self.report['branches'][-1]['steps']=self.branch_steps
                if self.depth<12 and self.branch_steps>=2:return self.back_to_shaft(t,'complete')
                self.failures=0
                self.mode='head'
                self.since=t
                return 'mine_brake',wait
            if t-self.since>=32:
                self.mode='retreat'
                self.since=t
                return 'mine_brake',wait
            return walk(self.goal)
        if self.still<2:return 'mine_brake',wait
        cam=turn(s,self.arm*90,0 if self.mode=='head' else 38)
        if max(abs(cam))>1:return 'aim',dict(camera=cam,**wait)
        if not self.swings:
            self.before=tuple(s.get(k,0) for k in ('cobblestone','dirt','coal'))
            self.start_patch=frame[52:76,52:76].astype('f').tolist()
        self.swings+=1
        if self.swings>=30:
            same=self.before==tuple(s.get(k,0) for k in ('cobblestone','dirt','coal'))
            quiet=np.abs(frame[52:76,52:76]-np.asarray(self.start_patch)).mean()<3
            self.swings=0
            if self.mode=='head':
                self.missed=bool(same and quiet)
                self.mode='feet'
            else:
                if self.missed and same and quiet:return self.rotate(t,'no_feedback')
                dx,dz=((0,1),(-1,0),(0,-1),(1,0))[self.arm]
                self.anchor=pos
                self.goal=(pos[0]+dx,pos[1]+dz)
                self.mode='move'
                self.since=t
        return 'chop',dict(attack=1,**wait)
