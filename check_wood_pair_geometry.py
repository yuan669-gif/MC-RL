import sys
from pathlib import Path
ROOT=Path('/mnt/d/2027-1/AI/Assignment2');sys.path.insert(0,str(ROOT))
from collect_wood_pairs import ray_block,angle_to,face_distance
state=dict(x=.5,y=64,z=.5,yaw=0,pitch=0)
assert ray_block(dict(hitType='block',x=.5,y=65.62,z=4),state)==(0,65,4)
state['yaw']=180
assert ray_block(dict(hitType='block',x=.5,y=65.62,z=-3),state)==(0,65,-4)
state['yaw']=90
assert ray_block(dict(hitType='block',x=-3,y=65.62,z=.5),state)==(-4,65,0)
state['yaw']=-90
assert ray_block(dict(hitType='block',x=4,y=65.62,z=.5),state)==(4,65,0)
assert ray_block(None,state) is None
yaw,pitch=angle_to(state,(.5,65.62,4.5));assert abs(yaw)<1e-6 and abs(pitch)<1e-6
assert abs(face_distance(state,(.5,65.62,4.5))-3.5)<1e-6
assert abs(face_distance(state,(-1.5,65.62,4.5))-3.5*(1.25**.5))<1e-6
print('WOOD_PAIR_GEOMETRY_OK hit-face block identity and camera target angles')
