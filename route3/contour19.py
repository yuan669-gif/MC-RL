"""Maintain a consistent side around a long barrier, never change the feet guard."""
from recovery19 import Continuity
import math
import numpy as np

class Contour(Continuity):
    def __init__(self,*args):
        super().__init__(*args)
        self.side=None
        self.peak=0
    def steer(self,t,s,radius=None,home=None):
        yaw=s['yaw']
        self.peak=max(self.peak,radius)
        before=len(self.events)
        stale=self.outward and t-self.outward[0]>=self.outward_ticks
        delta=super().steer(t,s,radius,home)
        if self.side is not None and (radius>=self.side[1]+3 or t-self.side[0]>320):
            self.side=None
        if not self.target and not delta and stale and self.outward[0]==t:
            self.events.append([t,'no_outward_progress',yaw,yaw])
        if len(self.events)==before:return delta
        reason=self.events[-1][1]
        dx,dz=s['x']-home[0],s['z']-home[1]
        bearing=math.degrees(math.atan2(-dx,dz)) if radius>0.5 else yaw
        # On the first sustained stall try one perpendicular heading.
        # Keep it long enough to leave the original obstruction.
        if self.side is None:
            heading=90*round(bearing/90)+90
            self.side=(t,self.peak,heading)
        elif reason=='blocked':
            heading=self.side[2]+90
            self.side=(self.side[0],self.side[1],heading)
        else:
            heading=self.side[2]
        self.sample=None
        self.outward=t,self.peak
        d=(heading-yaw+180)%360-180
        self.target=yaw+d if abs(d)>1 else None
        self.events[-1]=[t,'contour_'+reason,yaw,yaw+d]
        return float(np.clip(d,-30,30)) if self.target is not None else 0.

def attach(base):
    class Trial(base):
        def __init__(self):
            super().__init__()
            self.paths['explore']=Contour(80,1.,160)
    return Trial

if __name__=='__main__':
    p=Contour(80,1.,160)
    s=dict(x=0.,z=10.,yaw=0.)
    for i in range(80):assert p.steer(i,s,10,(0,0))==0
    for i in range(80,83):
        d=p.steer(i,s,10,(0,0))
        assert d==30
        s['yaw']+=d
    assert p.steer(83,s,10,(0,0))==0
    print('PASS 80 tick window and 30 degree turn cap')
