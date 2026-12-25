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
  self.assertEqual(self.a._safe_wood('forward',{'pov':im},self.s),'turn_right_big')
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
  self.assertEqual(self.a.phase,'wood')
  self.assertGreater(self.a.water_recovery_until,self.a.mem.ticks)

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

 def test_water_detour_never_queues_blind_backtracking(self):
  import numpy as np
  im=np.zeros((64,64,3),dtype=np.uint8);im[40:60,18:46]=[20,50,200]
  action=self.a._safe_wood('forward',{'pov':im},self.s)
  self.assertNotEqual(action,'back');self.assertNotIn('back',self.a.wood_escape)
 def test_oxygen_recovery_never_digs(self):
  self.s['air']=150;self.a.last_dry_position=(0,64,5)
  self.assertEqual(self.a.choose({},self.s),'forward_jump')
 def test_water_retry_limit_defers_survival_digging(self):
  self.a.water_recovery_until=320;self.a.phase='survival';self.a.last_dry_position=(0,64,5)
  self.assertEqual(self.a.choose({},self.s),'forward')

 def test_second_log_starts_measured_approach(self):
  self.a._remember_chop(self.s);self.a.tree_base_anchor=dict(self.a.tree_chop_anchor)
  self.a.tree_coordinate={'x':0.,'z':2.,'base_y':64.5,'level':1}
  self.a.tree_targets=[{'up':1,'pitch':0}];self.a.pending='chop'
  self.a._start_tree_follow(self.s)
  self.assertIsNotNone(self.a.tree_approach)
  self.a.tree_follow_until=480
  self.assertEqual(self.a._follow_tree(self.s,{}),'tree_step')
 def test_after_one_block_target_is_third_log(self):
  import math
  self.a.tree_base_anchor=dict(self.s,y=64.,pitch=math.degrees(math.atan2(1.12,2.)))
  self.a.tree_coordinate={'x':0.,'z':2.,'base_y':64.5,'level':2}
  self.a.tree_approach={'x':0.,'y':64.,'z':0.};self.a.tree_follow_until=480
  self.s.update(y=64.,z=1.)
  self.a._follow_tree(self.s,{})
  self.assertIsNone(self.a.tree_approach)
  self.assertTrue(self.a.tree_targets)
  self.assertTrue(all(t['up']==2 for t in self.a.tree_targets))
 def test_single_step_not_expanded_to_eight_ticks(self):
  self.a.pending='tree_step'
  self.assertEqual(len(self.a._emit([{'forward':1}],1)),1)

 def test_fixed_tree_coordinate_keeps_horizontal_position(self):
  self.a.tree_coordinate={'x':1.,'z':2.,'base_y':64.5,'level':1}
  second=self.a._coordinate_targets(self.s,1)[0]
  third=self.a._coordinate_targets(self.s,2)[0]
  self.assertEqual(third['height']-second['height'],1.)
  self.assertEqual(third['distance'],second['distance'])
 def test_second_log_matching_does_not_require_follow_branch(self):
  self.a.tree_coordinate={'x':0.,'z':2.,'base_y':64.5,'level':1}
  anchor=dict(self.s)
  self.assertTrue(self.a._matches_tree(anchor,65.5))
  anchor['yaw']=90
  self.assertFalse(self.a._matches_tree(anchor,65.5))

 def test_underside_can_confirm_without_side_bark_detector(self):
  import torch
  self.a.tree_coordinate={'x':0.,'z':1.,'base_y':64.5,'level':2}
  self.s.update(y=64.,pitch=-40)
  self.a.underside_detector=Mock(return_value=torch.full((1,1,56,56),12.))
  self.assertTrue(self.a._confirm_log({},self.s))
 def test_underside_not_used_for_untracked_ground(self):
  import torch
  self.a.underside_detector=Mock(return_value=torch.full((1,1,56,56),12.))
  self.s['pitch']=-40
  self.assertFalse(self.a._confirm_log({},self.s))
