import unittest
import numpy as np
from mc_rl.hunt_tracking import HuntTracker
class TrackingTests(unittest.TestCase):
 def test_lost_target_search_never_walks_before_expiry(self):
  tracker=HuntTracker();image=np.zeros((64,64,3),np.uint8);state=dict(yaw=10.,pitch=0.)
  tracker.arm(image,state,0)
  for tick in (8,32,64,120,159):
   self.assertIn(tracker.action(image,state,tick),('aim_left','aim_right','aim_up','aim_down'))
  self.assertIsNone(tracker.action(image,state,160))
 def test_rgb_patch_shift_changes_aim_direction(self):
  rng=np.random.default_rng(4);image=rng.integers(0,255,(64,64,3),dtype=np.uint8);tracker=HuntTracker();state=dict(yaw=0.,pitch=0.)
  tracker.arm(image,state,0)
  moved=rng.integers(0,255,(64,64,3),dtype=np.uint8);moved[24:40,36:52]=image[24:40,24:40]
  self.assertEqual(tracker.action(moved,state,8),'aim_right');self.assertEqual(tracker.reason,'rgb_reacquired')
 def test_memory_reset_does_not_keep_target(self):
  tracker=HuntTracker();tracker.arm(np.zeros((64,64,3),np.uint8),dict(yaw=0.,pitch=0.),0);tracker.reset()
  self.assertIsNone(tracker.action(np.zeros((64,64,3),np.uint8),dict(yaw=0.,pitch=0.),8))
 def test_fine_aim_executes_without_changing_network_action_indices(self):
  from mc_rl.task_env import TaskEnv
  from mc_rl.mock_env import MockSurviveEnv
  env=TaskEnv(lambda seed:MockSurviveEnv(seed=seed));env.reset('hunt',1);yaw=env.state['yaw'];ticks=env.mem.ticks
  env.step_macro('aim_right');self.assertGreater(env.state['yaw'],yaw);self.assertGreater(env.mem.ticks,ticks)
  with self.assertRaises(KeyError):env.step_macro('invalid_hunt_action')
  env.close()
