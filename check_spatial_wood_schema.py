import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
sys.path.insert(0,'/home/nxz/mc_upstream');sys.path.insert(0,str(ROOT/'experiments/wood_feedback_20261210/code'))
from final_bc_wood.privileged import _build_handlers
from wood_sensor_schema import spatial_targets,audited_ray_class,targets_from_record
from spatial_wood_model import SpatialWoodModel,masked_binary_loss
torch.set_num_threads(1)
base=_build_handlers()[2];capture={};handler=audited_ray_class(base,capture)()
fixture=np.arange(64*64*3,dtype=np.uint8).reshape(64,64,3)
for distance,within in ((3,True),(6,False)):
    info=dict(pov=fixture.tobytes(),LineOfSight=dict(hitType='block',type='log',distance=distance,inRange=within,x=.5,y=65.62,z=4))
    np.testing.assert_array_equal(handler.from_hero(info),base().from_hero(info))
    assert capture['full_ray']['distance']==distance
    target=spatial_targets(capture['full_ray'],True)
    assert target['center_log']==1 and target['log_reachable']==int(within)
    assert capture['rgb_sha256'] is not None
assert spatial_targets(None,False)['center_log']==-1
assert spatial_targets(None,True)['center_log']==-1
assert spatial_targets(dict(hitType='block',type='dirt',distance=1),True)==dict(center_log=0,log_reachable=-1,joint_choppable=0)
for distance, in_range, expected in ((4.25, True, 1), (4.7, False, 0), (4.25, None, -1)):
    ray = dict(hitType='block', type='log', distance=distance, inRange=in_range)
    assert spatial_targets(ray, True, reach_rule='engine') == dict(
        center_log=1, log_reachable=expected, joint_choppable=expected)
    assert spatial_targets(ray, True)['log_reachable'] == 0
assert targets_from_record(dict(provenance=dict(ray=None)))['center_log']==-1
assert targets_from_record(dict(provenance=dict(ray=None)))['joint_choppable']==0
assert targets_from_record(dict(provenance=dict(ray=dict(hit='block',type='log',distance=3))))['center_log']==1
assert targets_from_record(dict(provenance=dict(ray=None,full_ray_available=True,full_ray=dict(hitType='block',type='log',distance=6,inRange=False))))==dict(center_log=1,log_reachable=0,joint_choppable=0)
model=SpatialWoodModel();im=torch.randint(0,256,(2,64,64,3),dtype=torch.uint8)
result=model(im);changed=im.clone();changed[:,:16]=0;changed[:,48:]=0
torch.testing.assert_close(model(changed)['center_log_logits'],result['center_log_logits'])
assert result['material_heatmap_logits'].shape==(2,1,64,64)
logits=torch.tensor([1.,2.],requires_grad=True);loss=masked_binary_loss(logits,torch.tensor([-1,1]));loss.backward();assert logits.grad[0]==0 and logits.grad[1]!=0
logits=torch.tensor([1.,2.],requires_grad=True);masked_binary_loss(logits,torch.tensor([-1,-1])).backward();assert (logits.grad==0).all()
print('SPATIAL_SCHEMA_OK lossless legacy ray; out-of-range material retained; unknown masked; local center ignores distant pixels; finite outputs')
