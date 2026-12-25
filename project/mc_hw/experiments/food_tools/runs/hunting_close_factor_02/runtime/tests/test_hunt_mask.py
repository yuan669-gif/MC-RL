import unittest
import numpy as np,torch,cv2
from mc_rl.hunting import HuntNet,ACTIONS
from mc_rl.hunt_mask import MaskHuntNet,RegionTracker
class MaskTests(unittest.TestCase):
 def test_zero_mask_preserves_baseline(self):
  torch.set_num_threads(1);cfg=dict(vec_dim=12);old=HuntNet(**cfg).eval();new=MaskHuntNet(cfg).eval();new.initialize(dict(state_dict=old.state_dict()));p=torch.randint(0,256,(2,8,64,64,3),dtype=torch.uint8);v=torch.randn(2,8,12)
  with torch.no_grad():a=old(p,v)[0];b=new(p,torch.zeros(2,8,64,64,dtype=torch.uint8),v)
  torch.testing.assert_close(a,b[:,:len(ACTIONS)])
 def test_missing_target_has_no_mask(self):
  tracker=RegionTracker();self.assertEqual(tracker.update(np.zeros((64,64,3),np.uint8),10).sum(),0)
 def test_stale_track_clears(self):
  tracker=RegionTracker();tracker.image=np.zeros((64,64,3),np.uint8);tracker.points=np.ones((5,1,2),np.float32);tracker.last_tick=0;self.assertEqual(tracker.update(tracker.image,100).sum(),0);self.assertEqual(tracker.reason,'stale')
 def test_translation_tracks_foreground(self):
  rng=np.random.default_rng(1);image=np.zeros((64,64,3),np.uint8)+30;image[18:42,18:42]=rng.integers(50,255,(24,24,3),dtype=np.uint8);tracker=RegionTracker();self.assertTrue(tracker.arm(image,0,(.45,.45)));shifted=cv2.warpAffine(image,np.float32([[1,0,3],[0,1,2]]),(64,64));mask=tracker.update(shifted,8);self.assertGreater(mask.sum(),8);self.assertGreater(tracker.confidence,.6)
