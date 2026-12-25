"""Frozen diagnostic. Score the CURRENT direction only, never predict unseen paths."""
from recovery19 import Continuity
from predict19 import History,Forest,features,np,math

class Guide(Continuity):
    def __init__(self):
        super().__init__(80,1.,160)
        self.model=Forest()
        self.track=History()
        self.bad=[]
        self.decisions=[]
        self.defer=-1000

    def steer(self,t,s,radius=None,home=None):
        n=len(self.events)
        yaw=s['yaw']
        stale=self.outward is not None and t-self.outward[0]>=160
        step=super().steer(t,s,radius,home)
        if len(self.events)==n:
            if not(stale and not step and self.outward[0]==t):return step
            self.events.append([t,'no_outward_progress',yaw,yaw])
        if abs(s['pitch']-8)>12 or not self.track.rows or t-self.track.rows[0][0]<48:return step
        p=self.model.predict(np.r_[self.track.vec(),features(self.im)].astype('f'))
        reason=self.events[-1][1]
        pos=(s['x'],s['z'])
        mode='keep'
        if p>.65 and reason=='no_outward_progress' and t-self.defer>=160:
            self.target=None
            self.defer=t
            self.outward=t-112,self.outward[1]
            step=0.
            mode='defer'
        elif p<.36:
            self.bad=[b for b in self.bad if t-b[0]<=540 and math.dist(pos,b[1])<3]
            self.bad.append((t,pos,yaw))
            bearing=math.degrees(math.atan2(home[0]-pos[0],pos[1]-home[1])) if radius>.5 else yaw
            def rank(d):
                a=yaw+d
                close=min(abs((a-b[2]+180)%360-180) for b in self.bad)
                return min(90,close)/90+.38*math.cos(math.radians(a-bearing))
            d=max((90,-90,120,-120,150,-150,180),key=rank)
            self.target=yaw+d
            self.sample=None
            self.outward=t,self.outward[1]
            step=float(np.clip(d,-30,30))
            mode='detour'
        self.decisions.append([t,reason,round(p,4),mode,yaw,self.target])
        self.events[-1]=[t,mode+'_'+reason,yaw,yaw if self.target is None else self.target]
        return step

def attach(base):
    class Trial(base):
        def __init__(self):
            super().__init__()
            self.paths['explore']=Guide()
        def act(self,obs,env,t,s):
            path=self.paths['explore']
            if self.phase=='explore':
                path.im=obs['pov']
                path.track.add(t,s)
            return super().act(obs,env,t,s)
        def summary(self,t,s):
            r=super().summary(t,s)
            r['progress_policy']=self.paths['explore'].decisions
            return r
    return Trial

