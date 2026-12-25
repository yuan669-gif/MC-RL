"""Offline motion simulation, no Minecraft or model loading."""
import math
from home_shaft import Shaft, with_shaft, at_home

assert at_home((3.5,-2.5),(.5,.5))
assert at_home((-3,3),(0,0))
assert not at_home((3.01,0),(0,0))
assert not at_home((0,-3.01),(0,0))

s=dict(life=20,x=7.5,z=-3.5,y=72,food=20,air=300,hand='',pitch=-10,yaw=100)
q=Shaft((.5,.5),0)
assert q.choose(1550,s)[0]=='return_home'
assert q.choose(1749,s)[0]=='return_home'
assert q.choose(1750,s)[0]=='return_home' and q.relaxed
assert q.base is None
for tick in range(1751,1756):q.choose(tick,dict(s,x=3.5,z=3.5))
assert q.report['error_xz']==[3.,3.] and not q.report['exact']
q=Shaft((.5,.5),0)
arms=set()
for t in range(2500):
    name,a=q.choose(t,s)
    if name.startswith('stop_'):break
    p,y=a.get('camera',(0,0))
    assert max(abs(p),abs(y))<=30
    s['pitch']+=float(p)
    s['yaw']+=float(y)
    if a.get('forward'):
        s['x']-=math.sin(math.radians(s['yaw']))*.08
        s['z']+=math.cos(math.radians(s['yaw']))*.08
    if 'equip' in a:s['hand']=a['equip']
    if name=='shaft_dig':
        assert s['pitch']==90 and at_home((s['x'],s['z']),(.5,.5))
        s['y']-=1
    if name=='chop':
        assert s['y']==60 and a['attack']
        arms.add((q.arm,q.step,s['pitch']))
assert name=='stop_four_arms' and len(arms)==24 and q.report['exact'], (name,t,vars(q))
assert q.choose(t+1,dict(s,air=290))[0]=='stop_flood'
assert q.choose(t+1,dict(s,y=58))[0]=='stop_cave_drop'

class Base:
    phase='mine'
    def act(self,*args):return 'original'

assert with_shaft(Base)().act(None,None,t,dict(coal=1))=='original'
print('PASS return, depth 12, four arms, hazards, coal handoff',t)
