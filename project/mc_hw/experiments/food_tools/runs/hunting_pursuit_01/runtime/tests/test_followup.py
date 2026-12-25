import unittest
from mc_rl.hunt_followup import PursuitMemory
class FollowupTests(unittest.TestCase):
 def test_lost_target_memory_expires(self):
  m=PursuitMemory();s=dict(yaw=0.,pitch=10.);m.observe((.5,.5),s,10);self.assertIsNotNone(m.aim(s,50));self.assertIsNone(m.aim(s,107))
 def test_camera_turn_is_compensated(self):
  m=PursuitMemory();m.observe((.5,.5),dict(yaw=20.,pitch=10.),0);dy,dp=m.aim(dict(yaw=30.,pitch=10.),1);self.assertAlmostEqual(dy,-10.)
 def test_far_unrelated_target_is_rejected(self):
  m=PursuitMemory();s=dict(yaw=0.,pitch=10.);m.observe((.5,.5),s,0);self.assertFalse(m.compatible((.99,.5),s));self.assertTrue(m.compatible((.55,.5),s))
if __name__=='__main__':unittest.main()
