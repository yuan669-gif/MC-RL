"""Frozen observation-only hunting, with bounded rechecks after contact."""
import numpy as np
from active_hunt import angle, offset, snapshot
from validate_hunt04 import NewVision
from pursuit04 import Follow, follow_step
from close_hunt import make_close_hunter

def wolf(d):
    return d['wolf']>=.50 or (d['crop_wolf']>.92 and d['wolf']>.12)

def sky(im,d,pitch):
    if d['w']*d['h']>225 or pitch+offset(d['cy'])>0:
        return False
    x,y,u,v=d['box']
    p=im[max(0,int(y)):int(np.ceil(v)),max(0,int(x)):int(np.ceil(u))]
    if not p.size:return False
    r,g,b=p.astype(np.int16).transpose(2,0,1)
    return bool(((b>=235)&(g>=150)&(b>=g-5)&(g>=r-5)).mean()>.90
                and ((b-r)>32).mean()>.28)

class Recheck(Follow):
    def __init__(self):
        super().__init__()
        self.lost=None
        self.alarm=None
        self.wolves=[]

    def __call__(self,a,s,t,row,options,move):
        hot=0<=t-a.hit<=32 and not row.get('hurt') and not s['meat']
        if row.get('feedback')=='flash':
            self.hit=t
            self.bearing=a.lock
            self.pos=s['x'],s['z']
            self.missing=0
            self.lost=None
        conflict=any((abs(d['cx']-64)<26 and abs(d['cy']-64)<30)
                     or (d['box'][0]-2<=64<=d['box'][2]+2 and
                         d['box'][1]-2<=64<=d['box'][3]+2) for d in self.wolves)
        if hot and conflict:
            if self.alarm is None:self.alarm=t
            if t-self.alarm<12:
                a.last=t
                return move('wolf_observe')
            a.clear()
            self.hit=-100
            return move('wolf_leave',30,8-s['pitch'])
        self.alarm=None
        if not hot or any(x[2] for x in options):
            self.lost=None
        elif not row.get('pack_risk'):
            if self.lost is None:self.lost=t
            # A missed follow-up swing is evidence for a longer search.
            if t-self.lost < (16 if a.misses else 8):
                a.last=t
                dx=angle(a.lock-s['yaw'])
                return move('look_again',.55*dx,.45*(a.elev-s['pitch']),
                            2 if abs(dx)<22 and s['pitch']<45 and not a.stuck else 0)
        return super().__call__(a,s,t,row,options,move)

class Hunter:
    def __init__(self,vision=None):
        self.vision=vision or NewVision()
        self.agent=make_close_hunter(self.detect)
        self.agent.drop_search=self.check=Recheck()

    def detect(self,im):
        out=[]
        for d in self.vision(im):
            if wolf(d):self.check.wolves.append(d)
            elif sky(im,d,self.pitch):
                self.rejected+=1
                continue
            out.append(d)
        return out

    def choose(self,obs,t):
        self.pitch=snapshot(obs)['pitch']
        self.rejected=0
        self.check.wolves=[]
        row,m=follow_step(self.agent,obs,t)
        row.update(sky_reject=self.rejected,wolf_boxes=len(self.check.wolves))
        return row,m
