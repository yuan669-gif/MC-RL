"""Exploration only. Do not count a short floor inspection as a fresh start."""
from hunt_line import PathRecovery

class Continuity(PathRecovery):
    def reset(self):
        super().reset()
        self.previous_yaw=None
    def steer(self,t,s,radius=None,home=None):
        gap=t-self.last
        if 1<gap<=80 and self.previous_yaw is not None:
            # Respect an intervening safety turn. Allow the new direction a trial
            # before steering radially outwards again.
            self.target=None
            if abs((s['yaw']-self.previous_yaw+180)%360-180)>35:
                self.sample=None
                if self.outward is not None:
                    self.outward=(t,max(radius,self.outward[1]))
            self.last=t-1
        delta=super().steer(t,s,radius,home)
        self.previous_yaw=s['yaw']
        return delta

def attach(base):
    class Trial(base):
        def __init__(self):
            super().__init__()
            self.paths['explore']=Continuity(80,1.,160)
    return Trial

if __name__=='__main__':
    p=Continuity(80,1.,160)
    s=dict(x=0.,z=8.,yaw=0.)
    for i in (0,1,40,79):assert p.steer(i,s,8,(0,0))==0
    assert abs(p.steer(80,s,8,(0,0)))==30
    p=Continuity(80,1.,160)
    for i in (0,60,120):
        s["x"]=i/60
        assert p.steer(i,s,8,(0,0))==0
    s['yaw']=90
    assert p.steer(161,s,8,(0,0))==0
    s['x']=-2.
    assert p.steer(230,s,8.25,(0,0))==0
    print('PASS short gaps, turn grace, movement reset')

