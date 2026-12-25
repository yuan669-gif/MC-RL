"""Replay the ground probes and validate synthetic drops without starting Java."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
from footing import Footing,scale_depth

yy,xx=np.mgrid[:128,:128]-63.5
def texture(ratio):
    a=128+32*np.cos(xx/ratio*.61)+44*np.sin(yy/ratio*.72)+18*np.cos((xx+yy)/ratio*.4)
    return np.repeat(a.astype('uint8')[:,:,None],3,axis=2)

for ground in (False,True):
    for drop in range(7):
        height=1.54+drop
        estimated,score=scale_depth(texture(1),texture(height/(height+1.25)),1.25,ground)
        assert estimated==(drop if drop<=(3 if ground else 2) else None),(ground,drop,estimated,score)

root=Path(__file__).parent/'sprint07/47'
with np.load(root/'frames.npz') as z:
    frames=dict(zip(z['ticks'],z['frames']))
scans=json.loads((root/'result.json').read_text())['footing']['scans']
estimates=[scale_depth(frames[t-6],frames[t],1.2522,True)[0] for t,*_ in scans]
print('REPLAY',estimates)
assert estimates[:3]==[1,1,1]
g=Footing()
s=dict(x=1.,y=72.,z=2.,yaw=10.,pitch=90.,life=20,air=300,sky=1.,log=0)
env=NS(action_space=NS(no_op=dict))
safe=NS(detect_heat=lambda im:False)
g.checked_spawn=True
g.last_hp=20
for t in (90,210):
    g.start(s,t,False)
    g.mode='measure'
    g.jump=t-14
    g.x,g.y,g.z=1.,72.,2.
    g.drop=None
    _,name,_=g.before(frames[143],s,t,env,safe)
    assert name==('avoid_drop' if t==90 else 'retry_clockwise')
assert g.heading==100 and g.mode=='restore'
print('EDGE_OK')
