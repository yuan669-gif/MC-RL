import unittest
from unittest.mock import Mock
import numpy as np,torch
from mc_rl.models import ActorCritic
from mc_rl.features import snapshot,vector_size
from mc_rl.macros import NUM_MACROS,expand
from mc_rl.skill_chain import SkillChainAgent
class BCSafetyTests(unittest.TestCase):
 def setUp(self):
  m=ActorCritic(vector_size(),NUM_MACROS,arch='mlp')
  self.a=SkillChainAgent(m,m);self.a.learned_wood_only=True;self.s=snapshot({})
 def test_bc_chop_not_overridden(self):
  self.a._policy=Mock(return_value='chop')
  self.a._visual_wood=Mock(side_effect=AssertionError('visual takeover'))
  self.a._follow_tree=Mock(side_effect=AssertionError('geometry takeover'))
  self.assertEqual(self.a.choose({},self.s),'chop')
 def test_bc_water_forward_is_blocked(self):
  self.a._policy=Mock(return_value='forward')
  im=np.zeros((64,64,3),dtype=np.uint8);im[40:60,18:46]=[20,40,200]
  self.assertEqual(self.a.choose({'pov':im},self.s),'turn_right_big')
 def test_open_ground_preserves_bc_movement(self):
  self.a._policy=Mock(return_value='forward')
  self.assertEqual(self.a.choose({},self.s),'forward')
 def test_underwater_stall_swims_sideways(self):
  self.a.safety_move_stalls=3;self.s['air']=0
  self.assertEqual(self.a._recover_water(self.s),'swim_left')
  self.assertEqual(expand('swim_left',{'pitch':0},8),[{'left':1,'jump':1}])
 def test_stationary_dig_is_masked(self):
  self.a.phase='survival';self.a.safety_dig_stalls=3;self.a._policy=Mock(return_value='sneak')
  self.a.choose({},self.s)
  self.assertNotIn('dig_down',self.a._policy.call_args[0][4])
 def test_night_damage_prioritizes_cover(self):
  self.a.phase='survival';self.a.mem.ticks=16000;self.s.update(damage_recent=2,dirt=3)
  self.assertEqual(self.a.choose({},self.s),'seal_above')
 def test_turning_does_not_count_as_failed_movement(self):
  self.a.safety_last_pos=(0,64,0);self.a.pending='turn_right'
  self.a._observe_safety(self.s);self.assertEqual(self.a.safety_move_stalls,0)
if __name__=='__main__':unittest.main()
