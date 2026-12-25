"""Safety layer for the 3/10 BarkHunter. Default detector is still YOLO04."""
from collections import deque
import math
from bark04 import BarkHunter,wolf
from active_hunt import snapshot,angle,offset

class MissZones:
    def __init__(self):
        self.events=deque(maxlen=24)
        self.pending=None

    @staticmethod
    def close(a,b):
        return (math.dist(a[:3],b[:3])<=3 and abs(angle(a[3]-b[3]))<=48 and abs(a[4]-b[4])<=40)

    def resolve(self,t,result):
        if not self.pending:return
        loc=self.pending
        self.pending=None
        if result=='flash':
            self.events=deque((e for e in self.events if not self.close(loc,e[1])),maxlen=24)
        elif result=='no_flash':
            self.events.append((t,loc))

    def veto(self,t,loc):
        return sum(0<=t-time<=224 and self.close(loc,p) for time,p in self.events)>=2

class SafeHunter(BarkHunter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.zones=MissZones()
        self.heights=deque(maxlen=40)
        self.prev=None
        self.stall=0

    def detect(self,im):
        out=[]
        for d in super().detect(im):
            loc=(*self.xyz,self.s['yaw']+offset(d['cx']),self.s['pitch']+offset(d['cy']))
            x,y,u,v=d['box']
            blocked=self.zones.veto(self.now,loc) or (x<=64<u and y<=64<v and
                self.zones.veto(self.now,(*self.xyz,self.s['yaw'],self.s['pitch'])))
            if not wolf(d) and self.now-self.agent.hit>48 and blocked:
                self.skipped+=1
                continue
            out.append(d)
        return out

    def terrain(self,r,m):
        x,y,z=r['xyz']
        self.heights.append(y)
        high=y>=78 or y-min(self.heights)>=4 or max(self.heights)-y>=2.5
        if self.prev is not None:
            self.stall=self.stall+1 if math.dist(self.prev,(x,z))<.10 else 0
        self.prev=None
        if not high or r['air']<300 or r['action'] in ('surface','stop'):
            self.stall=0
            return
        if m.get('forward') or m.get('back'):
            m.update(sneak=1,jump=0)
            r['edge_guard']=True
            if m.get('forward'):
                self.prev=(x,z)
                if self.stall>=2 and not m.get('attack'):
                    self.agent.roam.failed.append(((x,z),r['yaw']))
                    self.agent.roam.reset()
                    self.agent.clear()
                    self.agent.last_move=None
                    self.agent.stuck=0
                    m.update(forward=0)
                    m['camera'][:]=[0,7.5]
                    r.update(action='edge_turn',walk_ticks=0)
                    self.prev=None
                    self.stall=0

    def choose(self,obs,t):
        self.s=snapshot(obs)
        self.xyz=tuple(self.s[k] for k in ('x','y','z'))
        self.now=t
        self.skipped=0
        r,m=super().choose(obs,t)
        if r.get('feedback'):
            prior=self.zones.pending
            self.zones.resolve(t,r['feedback'])
            if (prior and r['feedback']=='no_flash' and t-self.agent.hit>48
                    and self.zones.veto(t,prior) and r['action'] in ('aim','approach','reacquire')):
                self.agent.roam.failed.append(((self.xyz[0],self.xyz[2]),prior[3]))
                self.agent.roam.reset()
                self.agent.clear()
                self.agent.last_move=None
                r.update(action='leave_miss_zone',walk_ticks=0)
                m.update(forward=0,jump=0)
                m['camera'][:]=[0,7.5]
        if r['action']=='attempt':
            self.zones.pending=(*self.xyz,r['yaw'],r['pitch'])
        elif self.agent.pending is None:self.zones.pending=None
        r['zone_reject']=self.skipped
        self.terrain(r,m)
        return r,m
