"""Historical RGB tests for the surface policy. No game, privileged data or training."""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from landing_guard import landing,with_terrain


def frame(seed,t):
    path=Path(__file__).parent/'sprint08'/str(seed)/'frames.npz'
    with np.load(path) as z:
        return z['frames'][np.argmin(abs(z['ticks']-t))]


walk=dict(forward=1)
rock=frame(401,2098)
crown=frame(149,105)
for phase in ('explore','wood','craft','tools','hunt','night','eat','mine'):
    assert landing(rock,13,phase,walk)==(None if phase=='mine' else 'stone')
    assert landing(crown,90,phase,walk) is None
for seed,t,pitch in [(47,5616,8),(11,1844,8),(307,0,0),(47,2470,8)]:
    assert landing(frame(seed,t),pitch,'hunt',walk) is None

class Walk:
    phase='hunt'
    def __init__(self):
        self.feet=NS(mode=None)
    def act(self,obs,env,t,s):
        return dict(walk),'hunt_out',None

agent=with_terrain(Walk)()
env=NS(action_space=NS(no_op=dict))
s=dict(air=300,pitch=13,x=0,y=64,z=0)
assert agent.act(dict(pov=crown),env,0,dict(s,yaw=0,pitch=90))[0]['forward']
for t in range(3):
    a,name,_=agent.act(dict(pov=rock),env,t,dict(s,yaw=t*30))
    assert not a.get('forward') and a['camera'][1]==30
grass=frame(307,0)
assert agent.act(dict(pov=grass),env,3,dict(s,yaw=90))[0]['forward']
print('LANDING_GUARD_OK')
