import unittest
from unittest.mock import Mock
import torch
from mc_rl.models import ActorCritic
from mc_rl.features import vector_size,snapshot
from mc_rl.macros import NUM_MACROS
from mc_rl.skill_chain import SkillChainAgent
class WoodRecoveryTests(unittest.TestCase):
 def setUp(self):
  m=ActorCritic(vector_size(),NUM_MACROS,arch='mlp');self.a=SkillChainAgent(m,m);self.s=snapshot({})
 def test_false_positive_cannot_chop_forever(self):
  actions=[self.a._guard_wood('chop',self.s) for _ in range(8)]
  self.assertEqual(actions[-1],'back')
  self.assertIn('turn_right_big',self.a.wood_escape)
 def test_alternating_turns_commit_forward(self):
  actions=[self.a._guard_wood('turn_left' if i%2==0 else 'turn_right',self.s) for i in range(6)]
  self.assertEqual(actions[-1],'forward')
 def test_successful_log_gain_resets_chop_watchdog(self):
  self.a.chop_without_gain=7;self.a.last_log=0
  self.s['log']=1
  self.a._visual_wood=Mock(return_value='chop');self.a.visual_detector=object()
  self.assertEqual(self.a.choose({},self.s),'chop')
  self.assertEqual(self.a.chop_without_gain,1)
 def test_chop_recovery_looks_up_without_excessive_pitch(self):
  self.a.chop_without_gain=3
  self.assertEqual(self.a._guard_wood('chop',self.s),'look_up')
  self.a.chop_without_gain=3;self.s['pitch']=-60
  self.assertEqual(self.a._guard_wood('chop',self.s),'chop')

 def test_water_cancels_queued_forward(self):
  import numpy as np
  im=np.zeros((64,64,3),dtype=np.uint8);im[40:60,18:46]=[20,50,200]
  self.a.wood_escape=['forward','forward']
  self.assertEqual(self.a._safe_wood('forward',{'pov':im},self.s),'back')
  self.assertIn('turn_right_big',self.a.wood_escape)
 def test_blocked_foliage_is_cleared_instead_of_jump(self):
  import numpy as np
  im=np.zeros((64,64,3),dtype=np.uint8);im[20:46,20:44]=[30,130,20]
  self.s['stuck']=8
  self.assertEqual(self.a._safe_wood('forward_jump',{'pov':im},self.s),'chop')
 def test_sustained_blockage_turns_instead_of_jumping_forever(self):
  self.s['stuck']=15
  self.assertEqual(self.a._safe_wood('forward_jump',{},self.s),'turn_right_big')

 def test_follow_tree_expires_without_gain(self):
  self.a.tree_follow_until=480;self.a.mem.ticks=480
  self.assertIsNone(self.a._follow_tree(self.s))
 def test_follow_tree_stops_after_three_logs(self):
  self.a.tree_follow_until=480;self.s['log']=3
  self.assertIsNone(self.a._follow_tree(self.s))
 def test_follow_tree_preserves_harvest_heading(self):
  self.a.tree_follow_until=480;self.a.tree_follow_yaw=20
  self.assertEqual(self.a._follow_tree(self.s),'aim_right')

 def test_water_cooldown_preserves_current_route(self):
  import numpy as np
  im=np.zeros((64,64,3),dtype=np.uint8);im[40:60,18:46]=[20,50,200]
  self.a._safe_wood('forward',{'pov':im},self.s)
  route=list(self.a.wood_escape)
  self.a._safe_wood('forward',{'pov':im},self.s)
  self.assertEqual(self.a.water_detours,1);self.assertEqual(self.a.wood_escape,route)
 def test_repeated_water_failure_has_an_exit(self):
  import numpy as np
  im=np.zeros((64,64,3),dtype=np.uint8);im[40:60,18:46]=[20,50,200]
  for tick in (0,160,320,480):
   self.a.mem.ticks=tick;self.a._safe_wood('forward',{'pov':im},self.s)
  self.assertEqual(self.a.phase,'survival')

 def test_geometry_contains_known_two_meter_target(self):
  import math
  anchor={'y':64.,'pitch':math.degrees(math.atan2(1.62-.5,2.))}
  targets=self.a._tree_pitch_targets(anchor)
  expected=math.degrees(math.atan2(1.62-1.5,2.))
  self.assertTrue(any(abs(t['pitch']-expected)<1e-6 for t in targets))
  self.assertTrue(all(math.hypot(t['distance'],t['height']-65.62)<=4.00001 for t in targets))
 def test_tree_aim_macro_uses_absolute_geometry(self):
  from mc_rl.macros import expand
  for repeat in (1,8):
   s={'pitch':30.,'_tree_target_pitch':-23.7}
   action=expand('tree_aim',s,repeat)[0]
   self.assertAlmostEqual(float(action['camera'][0])*repeat,-53.7,places=4)
 def test_geometry_scan_never_chops_without_rgb_confirmation(self):
  self.a.tree_follow_until=480
  self.a.tree_targets=[{'pitch':0.,'bounds':[-2,2]}]
  self.assertEqual(self.a._follow_tree(self.s,{}),'noop')
 def test_moving_from_harvest_position_cancels_geometry(self):
  self.a._remember_chop(self.s);self.a.tree_follow_until=480
  self.s['x']=1.
  self.assertIsNone(self.a._follow_tree(self.s,{}))
