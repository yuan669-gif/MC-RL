"""Exercise the four-tick hunt macro without launching Minecraft."""
from types import SimpleNamespace as NS
from hunt_line import with_hunt


class Day:
    phase='hunt'
    started=4900
    course=NS(main=0)
    h=NS(check=NS(wolves=[]),agent=NS(lock=10,elev=0))
    safety=NS(reflex=lambda *args:None)

    def surface(self,o,e,t,s,decide):
        return decide(o,e,t,s)


d=with_hunt(Day)()
env=NS(action_space=NS(no_op=dict))
s=dict(x=1,y=64,z=2,yaw=0,pitch=8,air=300)


def decide(o,e,t,state):
    if t%4==0:
        name='approach' if 4904<=t<4932 or t==5000 else 'survey'
        d.row=dict(tick=t,action=name,feedback={4904:'no_flash',4908:'flash'}.get(t))
    return dict(forward=1,sprint=1),d.row['action'],d.row if t%4==0 else None


def step(t):
    return d.surface(dict(pov=None),env,t,s,decide)


assert [step(4900+i)[0]['forward'] for i in range(4)]==[1,1,1,1]
assert [step(4904+i)[0]['forward'] for i in range(4)]==[1,1,0,0]
assert d.line.origin==(1,64,2)
assert all(not step(t)[0]['forward'] for t in range(4908,4912))
assert step(4912)[0]['forward']
assert step(4924)[1]=='approach'
s.update(z=25)
assert step(4996)[1]=='hunt_out'
assert step(5000)[1]=='approach'
assert step(5004)[1]=='hunt_out'
s.update(yaw=180)
assert step(5008)[0]['forward']
s.update(z=2)
assert step(5012)[1]=='hunt_out'
from hunt_line import weak_only,PathRecovery
import numpy as np
detail=dict(ignored_wolf_boxes=1)
assert weak_only(detail,[dict(obj=.35,crop_wolf=.03)])
assert not weak_only(detail,[dict(obj=.75,crop_wolf=.03)])
assert not weak_only(detail,[dict(obj=.45,crop_wolf=.75)])
assert not weak_only({},[dict(obj=.3,crop_wolf=.03)])
path=PathRecovery()
for t in range(16):assert path.steer(t,s)==0
for t,yaw in enumerate((180,-150,-120),16):
    assert path.steer(t,dict(s,yaw=yaw))==30
for t in range(19,100):
    assert path.steer(t,dict(s,yaw=-90,x=t*.08))==0
assert len(path.events)==1
for sign in (-1,1):
    out=PathRecovery(80,1.,160)
    for t in range(80):assert out.steer(t,dict(s,x=sign*10,z=0,yaw=0),10.,(0,0))==0
    assert out.steer(80,dict(s,x=sign*10,z=.99,yaw=0),10.1,(0,0))==-sign*30
    assert out.events[-1][1]=='blocked' and out.target==-sign*90
out=PathRecovery(80,1.,160)
for t in range(160):
    assert out.steer(t,dict(s,x=10,z=t//80,yaw=0),10.,(0,0))==0
assert out.steer(160,dict(s,x=10,z=0,yaw=0),11.99,(0,0))==-30
assert out.events[-1][1]=='no_outward_progress' and out.target==-90
out=PathRecovery(80,1.,160)
for t in range(321):
    assert out.steer(t,dict(s,x=t//80),10.+2*(t//160),(0,0))==0
def prey(o,e,t,state):
    if t%4==0:
        d.row=dict(tick=t,action='survey',candidates=int(t in (4988,4996)))
        if t==4988:d.row.update(target=dict(kind='cow'),action='approach')
        if t==4996:d.row.update(track_hint=['cow',10.,0.])
    return dict(forward=1),d.row['action'],d.row

d=with_hunt(Day)()
s.update(z=2,yaw=0)
for tick in range(4984,5024):
    s['z']=2+min(tick-4984,4)*.5
    a,n,row=d.surface(dict(pov=None),env,tick,s,prey)
    if tick<4988:assert n=='hunt_out' and a['forward']
    elif tick<4992:assert n=='approach' and a['forward']==int(tick<4990)
    elif tick<5020:assert n=='hold_prey' and not a.get('attack')
    else:assert n=='hunt_out'
assert d.line.changes==[[4988,'pursue','cow'],[5020,'search','lost']]
d=with_hunt(Day)()
s.update(z=2,yaw=90)
for t in (4996,5004,5012):
    a,name,_=step(t)
    assert a['forward'] and a['camera'][1]==0 and name=='hunt_out'
def contact(o,e,t,state):
    if t%4==0:
        d.row=dict(tick=t,action='aim',target=dict(kind='pig'),near=True,
                   feedback='flash' if t==4904 else None)
    return dict(forward=1,camera=[1,2],attack=int(t in (4900,4916))),'aim',d.row

d=with_hunt(Day)()
for t in range(4900,4917):
    a,name,row=d.surface(dict(pov=None),env,t,s,contact)
    assert not a['forward'] and a['camera']==[1,2] and name=='aim'
    assert a['attack']==int(t in (4900,4916))
assert d.line.hits==[4904]
def chase(o,e,t,state):
    if t%4==0:
        d.h.agent.lock=[178,-178,-174][(t-4900)//4]
        dist=[4,2.5,1.9][(t-4900)//4]
        d.row=dict(tick=t,target=dict(kind='cow',range_estimate=dist))
    return dict(forward=1,camera=[0,0]),'approach',d.row

d=with_hunt(Day)()
actions=[d.surface(dict(pov=None),env,t,s,chase)[0] for t in range(4900,4912)]
assert [a['forward'] for a in actions]==[1,1,1,1,1,1,1,0,1,0,0,0]
assert 0<actions[4]['camera'][1]<=2
assert d.surface(dict(pov=None),env,4912,dict(s,meat=1),chase)[1]=='meat_secured'
print('HUNT_LINE_OK')
