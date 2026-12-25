"""Offline checks for movement timers and local mining commands."""
import numpy as np
from hunt_line import PathRecovery
from local_shaft import LocalShaft

s=dict(x=4.,z=7.5,y=72.,yaw=0.,pitch=0.,air=300,hand='air')
path=PathRecovery(80)
assert not any(path.steer(t,s) for t in range(80))
for t in range(80,83):
    assert path.steer(t,s)==30
    s['yaw']+=30
assert not any(path.steer(t,s) for t in range(83,163))
assert path.steer(163,s)==30
path.reset()
for t in range(180):
    assert path.steer(t,dict(s,x=t//70))==0

q=LocalShaft((999,999),0)
frame=np.zeros((128,128,3),dtype='uint8')
frame[:,::2]=80
hits=set()
for t in range(1800):
    name,a=q.choose(t,s,frame)
    assert a.get('sneak') and name!='return_home'
    pitch,yaw=a.get('camera',(0,0))
    s['pitch']+=float(pitch)
    s['yaw']+=float(yaw)
    if 'equip' in a:s['hand']=a['equip']
    if name=='shaft_dig':
        hits.add(round(s['yaw'])%360)
        if len(hits)==2:
            assert hits=={90,270}
            s['y']-=1
            hits.clear()
    if name=='turn_mine':break
assert q.depth==12 and q.report['turns']==[[t,'no_feedback',0]]
q.mode='move'
q.anchor=(4.,7.5)
q.goal=(4.,8.5)
q.since=t
for now in range(t+1,t+34):
    name,a=q.choose(now,s,frame)
    assert a.get('sneak')
assert name=='turn_mine' and q.arm==1
assert q.choose(now+1,dict(s,y=58),frame)[0]=='stop_cave_drop'
assert q.choose(now+2,dict(s,air=250),frame)[0]=='stop_flood'
print('PASS exploration timeout, two columns, crouch, rotation, hazards')
