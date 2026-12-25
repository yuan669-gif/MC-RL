"""Frozen 05 candidate, camera and ordinary state only."""
import numpy as np
from safe_hunt05 import SafeHunter,wolf,angle,offset
from cross04 import Track

def chestnut(im,d):
    x,y,u,v=map(int,d['box'])
    p=im[max(0,y):v,max(0,x):u].astype(np.int16)
    if not p.size:return False
    r,g,b=p.transpose(2,0,1)
    if ((r>g+55)&(r>b+55)&(r>95)).mean()>.20:return False
    return bool(((r>1.45*g)&(r>1.65*b)&(r>52)&(g>b*1.14)).mean()>.17)

class RecoverTrack(Track):
    last_contact=-100
    def __call__(self,a,s,t,row,options,move):
        if row.get('feedback')=='flash':
            self.repeat=t-self.last_contact<=36
            self.last_contact=t
        # After repeated hits, allow a short walk during a steep downward
        # reacquisition instead of looking straight down until timeout.
        if (getattr(self,'repeat',False) and 12<=t-a.hit<=28 and s['pitch']>48
                and not options and not self.wolves and not a.stuck and not row.get('hurt')
                and self.hit==a.hit and not s['meat']):
            dx=angle(self.bearing-s['yaw'])
            if abs(dx)<35 and np.hypot(s['x']-self.pos[0],s['z']-self.pos[1])<2:
                return move('collect_pass',.5*dx,32-s['pitch'],2)
        # Continue toward the last confirmed bearing after a short disappearance.
        # Do not push through a visible alternative, a hazard or a wolf veto.
        if (32<t-a.hit<=48 and self.hit==a.hit and not options and not self.wolves
            and not row.get('hurt') and not s['meat'] and not a.stuck and
            t-a.last_attack>12 and self.lost is not None):
            dx=angle(self.bearing-s['yaw'])
            if abs(dx)<35 and np.hypot(s['x']-self.pos[0],s['z']-self.pos[1])<3:
                return move('collect_pass',.6*dx,25-s['pitch'],3)
        return super().__call__(a,s,t,row,options,move)

class RecoverHunter(SafeHunter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.agent.drop_search=self.check=RecoverTrack()
        self.caution=-1
        self.horse=[]

    def detect(self,im):
        out=[]
        det=super().detect(im)
        self.horse=[(t,y) for t,y in self.horse if self.now-t<=20]
        for d in det:
            if not wolf(d) and d['kind']=='cow' and chestnut(im,d):
                self.horse.append((self.now,self.s['yaw']+offset(d['cx'])))
        for d in det:
            yaw=self.s['yaw']+offset(d['cx'])
            if not wolf(d) and any(abs(angle(yaw-h))<40 for _,h in self.horse):
                self.horses+=1
                continue
            out.append(d)
        return out

    def choose(self,obs,t):
        self.horses=0
        self.view=obs['pov']
        r,m=super().choose(obs,t)
        r['horse_reject']=self.horses
        return r,m

    def terrain(self,r,m):
        t=r['tick']
        y=r['xyz'][1]
        # Proxy for distant ground or a broken canopy in the lower field.
        p=self.view[80:125,32:96].astype(np.int16)
        red,g,b=p.transpose(2,0,1)
        texture=(np.abs(np.diff(p,axis=1)).mean(2)>15).mean()
        foliage=((g<48)&(g>red*1.25)).mean()
        falling=self.heights and self.heights[-1]-y>.40
        if falling or (r['pitch']<36 and (texture>.25 or (texture>.20 and foliage>.07))):
            self.caution=t+12
        if r['action']=='track_pink' and not self.check.wolves and not r.get('hurt') and not self.agent.stuck:
            if abs(float(m['camera'][1]))<2 and -15<r['pitch']<42 and t-self.agent.hit>=8:
                m['forward']=1
                r.update(walk_ticks=2,pink_step=True)
                self.agent.last_move=self.agent.pos
        if t<=self.caution or m.get('back'):
            super().terrain(r,m)
        else:
            self.heights.append(y)
            self.prev=None
            self.stall=0
