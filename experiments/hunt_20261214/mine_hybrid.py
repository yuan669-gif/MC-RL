"""Bounded mining actions. No map identifiers, teacher observations or training."""
import math
from mine_live import Frozen,main,np

def turn(d):
    return (d+180)%360-180

class Hybrid(Frozen):
    def plan_angles(self,depth,foot,step):
        return [5.,foot,step] if depth<10 else [5.,foot]

    def __init__(self):
        super().__init__()
        self.heading=None
        self.wait=0
        self.origin=None
        self.blocked=0
        self.replan()

    def replan(self):
        self.stage=0
        self.hits=0
        self.angles=None
        self.ref=None

    def choose(self,im,s,t):
        name,_,p=self.predict(im,s)
        x,y,z=[s[k] for k in 'xyz']
        if self.heading is None:
            self.base=round(y)
            self.heading=round(s['yaw']/90)*90
            if name.startswith('yaw'):self.heading+=90 if name.startswith('yaw+') else -90
        depth=self.base-round(y)
        meta=dict(raw=name,probs=p,depth=depth,stage=self.stage,hits=self.hits,
                  blocked=self.blocked,heading=self.heading)
        def move(label,**kw):return label,kw,meta
        def aim(pitch):
            dy=turn(self.heading-s['yaw'])
            dp=pitch-s['pitch']
            if abs(dy)>2 or abs(dp)>2:
                return move('aim',camera=np.clip([dp,dy],-30,30).astype(np.float32)/4)
        if s['air']<300:
            self.replan()
            self.origin=None
            return move('surface',forward=1,jump=1,camera=np.array([max(-30,min(0,-12-s['pitch']))/4,0],np.float32))
        if s['torch']:return aim(60) or move('place_torch',place='torch')
        if s['coal'] and s['stick']:return move('craft_torch',craft='torch')
        if s['hand']!='wooden_pickaxe':return move('equip_pickaxe',equip='wooden_pickaxe')
        if t<self.wait or abs(y-round(y))>.025:return move('settle')
        if self.origin is not None:
            dist=math.hypot(x-self.origin[0],z-self.origin[1])
            meta['travel']=dist
            self.blocked=self.blocked+1 if dist<.2 else 0
            if self.blocked>=2 and getattr(self,'turn_on_stall',True):
                self.heading+=90
                self.blocked=0
                meta['divert']=True
            self.origin=None
            self.replan()
        if self.angles is None:
            # Clear head, feet and only the next step, never the block underfoot.
            a=math.radians(self.heading)
            dx,dz=round(-math.sin(a)),round(math.cos(a))
            boundary=(math.floor(x)+.5-x)*dx+(math.floor(z)+.5-z)*dz+.5
            center=boundary+.5
            foot=math.degrees(math.atan2(1.12,center))
            step=min(70,math.degrees(math.atan2(2.12,center)),
                     math.degrees(math.atan2(1.55,max(.01,boundary))))
            self.angles=self.plan_angles(depth,foot,step)
        if self.hits:
            roi=im[27:37,27:37].astype(float)
            change=float(np.abs(roi-self.ref).mean())
            meta['change']=change
            # Expert actions usually break soil/stone in 5-6 decisions. Keep
            # mining longer if BC still predicts attack and little has changed.
            limit=13 if self.blocked or (p[0]>.5 and change<10) else 7
            ready=self.hits>=6 and (change>=12 or p[0]<.35)
            if getattr(self,'ore_hint',False):
                ready=self.hits>=12
                limit=13
            if ready or self.hits>=limit:
                self.stage+=1
                self.hits=0
                meta['release']='feedback' if ready else 'cap'
        if self.stage==len(self.angles):
            self.origin=(x,z)
            self.wait=t+12
            return move('walk',forward=1)
        target=self.angles[self.stage]
        meta.update(stage=self.stage,target=target)
        adjusting=aim(target)
        if adjusting:return adjusting
        if not self.hits:self.ref=im[27:37,27:37].astype(float)
        self.hits+=1
        return move('chop',attack=1)

if __name__=='__main__':main(Hybrid,'mine_hybrid01')
