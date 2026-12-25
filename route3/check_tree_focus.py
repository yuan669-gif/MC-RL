"""Offline checks for lock continuity, visual pickup and stuck recovery."""
import numpy as np
from tree_focus import TreeLock, Escape, Sweep

lock=TreeLock()
center=[56,24,72,98,.65]
edge=[88,24,108,92,.99]
assert lock.select([edge,center],0,0)==center
# The camera moved right. The old tree is now left of the new crosshair.
left=[37,24,53,98,.65]
assert lock.select([center,left],4,30)==left
for t in (8,12,16):assert lock.select([center],t,30) is None
assert lock.select([center],20,30)==center
assert lock.select([edge],80,30)==edge

s=dict(x=0,y=70,z=0,air=300,life=20,log=0,yaw=0)
im=np.full((64,64,3),[102,70,40],np.uint8)
e=Escape()
for t,d in enumerate([10,-10,10]):assert e.step(t,s,im,d) is None
for i in range(3):
    assert e.step(i+3,dict(s,yaw=i*30),im,-10)==30
f=im.copy()
f[:]=[78,157,60]
assert e.step(6,dict(s,yaw=90),f,-10)==0
assert e.step(18,dict(s,yaw=90),f,-10)==30
assert e.step(19,dict(s,yaw=120),f,-10)==0
assert e.step(30,dict(s,x=2),f,0) is None
class Parent:
    def choose(self,frame,s):return 'original'
class Test(Sweep,Parent):
    phase='pickup'
    start_logs=sweep=pickup_moves=0
    cut_pose=(0,70,0)
    removed=True
    waits=4
    extra=8
p=Test()
im[:,36:]=[70,146,60]
for i in range(24):
    assert p.choose(im,s)=='tree_step'
    assert p.pickup_key==('right' if i<9 else 'forward')
    assert p.choose(im,dict(s,log=1))=='original'
assert p.choose(im,s)=='original'
assert not s['log']
print('TREE_FOCUS_OK')
