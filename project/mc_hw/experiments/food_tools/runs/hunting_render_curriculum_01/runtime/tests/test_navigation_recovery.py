import unittest
from unittest.mock import Mock
from collections import deque
import numpy as np
from mc_rl.hunt_navigation import horizontal_camera,AttackBudget,NavigationHuntAgent,SearchRelocator
from mc_rl.hunt_natural_control import CenterFilter
class RecoveryTests(unittest.TestCase):
 def test_low_view_can_return_to_horizontal(self):self.assertEqual(horizontal_camera([-10,0],40)[0],-10)
 def test_camera_cannot_cross_horizon(self):self.assertEqual(horizontal_camera([-10,0],3)[0],-3)
 def test_existing_sky_view_repaired(self):self.assertGreater(horizontal_camera([-10,0],-5)[0],0)
 def test_six_strikes_without_gain_blocks_target(self):
  b=AttackBudget()
  for i in range(6):b.strike(i*16,10,0,0)
  self.assertTrue(b.blocked(100,10,0,0));self.assertEqual(b.resets,1)
 def test_meat_gain_resets_attack_budget(self):
  b=AttackBudget();b.observe_meat(0)
  for i in range(6):b.strike(i*16,10,0,0)
  b.observe_meat(1);self.assertFalse(b.blocked(100,10,0,0))
 def test_different_target_does_not_inherit_ban(self):
  b=AttackBudget()
  for i in range(6):b.strike(i*16,10,0,0)
  b.strike(100,90,0,0);self.assertFalse(b.blocked(101,90,0,0))
 def test_rejected_candidate_preserves_scan_progress(self):
  a=object.__new__(NavigationHuntAgent);a.attack_budget=AttackBudget();a.recover_horizontal=True;a.nav_level_initialized=True;a.escape=[];a.nav_last_meat=None;a.vision_tick=100;a.reject_until=0;a.detected=dict(kind='animal',center=(.5,.1));a.current_mask=np.ones((64,64),np.uint8);a.last_detection=100;a.nav_filter=CenterFilter();a.target_bearing=None;a.target_seen_count=0;a.search_plan=SearchRelocator();a.search_plan.scan=225.;a.region=Mock();a.mask_history=deque();a.upward_resets=0;a.motion_resets=0;a.nav_disengagements=0
  action=a._food_action({},dict(meat=0,pitch=10,yaw=0,x=0,z=0),set());self.assertEqual(action,'turn_right');self.assertEqual(a.search_plan.scan,225.)
