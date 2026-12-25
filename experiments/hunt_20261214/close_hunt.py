"""Opt-in two-block visual gate and bounded recovery of drops after a hit."""
import math
from feedback_hunt import make_feedback_hunter

# Approximate median of the scale*distance distribution in range_samples.py.
# This estimates horizontal separation, not a raycast or an entity position.
SCALE = {'cow':50.,'pig':39.,'sheep':43.,'chicken':24.}
LIMIT = 2.

def distance(d):
    # Reduce wide-angle magnification for boxes away from the optical axis.
    r2=((d['cx']-64)**2+(d['cy']-64)**2)/(32*32)
    size=math.sqrt(d['w']*d['h'])/(1+r2)**.75
    return SCALE[d['kind']]/max(size,1e-6)

def in_reach(d):
    d['range_estimate']=distance(d)
    return d['range_estimate']<=LIMIT

class DropSearch:
    """A local red flash followed by disappearance is a hint, not a kill label."""
    def __init__(self):
        self.hit=-100
        self.missing=0

    def __call__(self,agent,s,t,row,options,move):
        if row.get('feedback')=='flash':
            self.hit=t
            self.bearing=agent.lock
            self.pos=s['x'],s['z']
            self.missing=0
        if agent.hit!=self.hit or not 0<=t-self.hit<=32 or agent.pending is not None:
            return None
        if row.get('hurt') or row.get('pack_risk') or s['meat']>0:
            self.hit=-100
            return None
        # Continue normal pursuit while the same target is visible.
        if any(linked for _,_,linked,_,_ in options):
            self.missing=0
            self.bearing=agent.lock
            return None
        self.missing+=1
        if self.missing==1 and t-self.hit<=8:
            return None
        dist=math.dist(self.pos,(s['x'],s['z']))
        row['drop_travel']=dist
        row['drop_age']=t-self.hit
        delta=(self.bearing-s['yaw']+180)%360-180
        if dist>=3.0 or agent.stuck>=2:
            self.hit=-100
            agent.clear()
            return move('drop_wait',0,22-s['pitch'])
        # Let stronger hazards preempt this option in ActiveHunter.choose.
        return move('drop_search',.7*delta,22-s['pitch'],
                    3 if abs(delta)<32 else 0,jump=int(agent.stuck>0))

def make_close_hunter(vision=None):
    agent=make_feedback_hunter(vision)
    agent.in_reach=in_reach
    agent.drop_search=DropSearch()
    return agent
