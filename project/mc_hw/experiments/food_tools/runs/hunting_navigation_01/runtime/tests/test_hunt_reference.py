import unittest
import numpy as np,torch
from mc_rl.hunting import HuntNet,ACTIONS
from mc_rl.hunt_reference import ReferenceHuntNet,GOAL_ACTIONS,relative_pose,center_mask
class ReferenceTests(unittest.TestCase):
 def test_initialization_preserves_baseline_logits(self):
  torch.set_num_threads(1);torch.manual_seed(3);cfg=dict(vec_dim=12,hidden=128,vec_mask=None);old=HuntNet(**cfg).eval();new=ReferenceHuntNet(cfg).eval();new.initialize(dict(state_dict=old.state_dict()));p=torch.randint(0,256,(2,8,64,64,3),dtype=torch.uint8);v=torch.randn(2,8,12)
  with torch.no_grad():
   expected=old(p,v)[0];actual=new(p,v,p[:,0],torch.ones(2,64,64),torch.zeros(2,8,4),torch.zeros(2,8,dtype=torch.long))[0]
  torch.testing.assert_close(expected,actual[:,:len(ACTIONS)])
 def test_pose_wrap(self):
  pose=relative_pose(dict(yaw=-179,pitch=10),dict(yaw=179,pitch=1),100,90);self.assertAlmostEqual(float(pose[0]),np.sin(np.deg2rad(2)),places=6);self.assertEqual(center_mask().sum(),256)
 def test_reference_can_affect_output(self):
  torch.set_num_threads(1);cfg=dict(vec_dim=12);net=ReferenceHuntNet(cfg).eval();p=torch.zeros(1,8,64,64,3,dtype=torch.uint8);v=torch.zeros(1,8,12);m=torch.ones(1,64,64);pose=torch.zeros(1,8,4);prev=torch.zeros(1,8,dtype=torch.long)
  with torch.no_grad():
   a=net(p,v,p[:,0],m,pose,prev)[2];b=net(p,v,p[:,0]+255,m,pose,prev)[2]
  self.assertGreater(float((a-b).abs().max()),1e-6)
