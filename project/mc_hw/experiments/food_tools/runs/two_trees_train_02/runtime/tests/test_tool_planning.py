import unittest
from unittest.mock import Mock
import torch
from mc_rl.models import ActorCritic
from mc_rl.macros import NUM_MACROS,MACROS
from mc_rl.features import vector_size,snapshot
from mc_rl.skill_chain import SkillChainAgent
from mc_rl.mock_env import MockSurviveEnv
class ToolPlanningTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1)
  m=ActorCritic(vector_size(),NUM_MACROS,arch='mlp')
  self.a=SkillChainAgent(m,m)
 def test_three_logs_make_both_tools_with_one_table_one_stick_batch(self):
  env=MockSurviveEnv(seed=1,action_repeat=1,privileged=False);obs=env.reset()
  env.inv['log']=4;obs=env._obs()
  for i in range(400):
   obs,_,done,_=env.step(self.a(obs,env))
   if self.a.phase=='survival':break
  self.assertEqual(env.inv['wooden_sword'],1)
  self.assertEqual(env.inv['wooden_pickaxe'],1)
  self.assertEqual(self.a.macros.count('craft_stick'),1)
  self.assertEqual(self.a.macros.count('craft_table'),1)
  self.assertEqual(env.inv['planks'],1)
  self.assertEqual(env.inv['log'],1)
 def test_partial_inventory_finishes_pickaxe_without_new_logs(self):
  s=snapshot({});s.update(wooden_sword=1,stick=2,planks=3,table_near=1)
  self.a.mem.table_pos=(0,64,1)
  self.assertEqual(self.a._tool_action(s),'craft_pickaxe')
 def test_distant_table_does_not_trigger_duplicate_table(self):
  s=snapshot({});s.update(wooden_sword=1,stick=2,planks=3,table_offset=(0,0,8),table_near=0,yaw=0)
  self.a.mem.table_pos=(0,64,8)
  self.assertEqual(self.a._tool_action(s),'forward')
 def test_survival_cannot_spend_recipe_materials(self):
  s=snapshot({});self.a.phase='survival';self.a._policy=Mock(return_value='sneak')
  self.a.choose({},s)
  allowed=self.a._policy.call_args[0][4]
  self.assertNotIn('craft_stick',allowed)
  self.assertNotIn('craft_table',allowed)
 def test_tools_take_priority_over_food(self):
  s=snapshot({});s.update(wooden_sword=1,stick=2,planks=3,table_near=1)
  self.a.food_model=self.a.wood_model;self.a.mem.table_pos=(0,64,1)
  self.assertEqual(self.a.choose({},s),'craft_pickaxe')

 def test_late_materials_reopen_craft_once(self):
  s=snapshot({});s['log']=4;self.a.phase='survival';self.a.mem.ticks=11500
  self.assertEqual(self.a.choose({},s),'craft_planks')
  self.assertEqual(self.a.late_craft_until,12100)
  self.a.mem.ticks=11600;self.a.choose({},s)
  self.assertEqual(self.a.late_craft_until,12100)
 def test_late_craft_expiry_and_low_health_return_to_survival(self):
  s=snapshot({});s['log']=4;self.a.phase='survival';self.a.mem.ticks=11500
  self.a.choose({},s);self.a._policy=Mock(return_value='sneak')
  self.a.mem.ticks=12100
  self.assertEqual(self.a.choose({},s),'sneak')
  self.assertEqual(self.a.phase,'survival')
 def test_late_craft_does_not_start_when_unsafe(self):
  s=snapshot({});s.update(log=4,life=10)
  self.a.phase='survival';self.a.mem.ticks=11500;self.a._policy=Mock(return_value='sneak')
  self.assertEqual(self.a.choose({},s),'sneak');self.assertFalse(self.a.late_craft_used)

 def test_three_raw_logs_wait_for_fourth(self):
  s=snapshot({});s['log']=3
  self.assertIsNone(self.a._tool_action(s))
 def test_fourth_log_does_not_force_another_tree_change(self):
  s=snapshot({});self.a.collected_logs=4
  self.a.tree_coordinate={'x':0,'z':2,'base_y':64.5,'level':1}
  self.a._leave_harvested_tree(s)
  self.assertIsNone(self.a.tree_change_origin)
 def test_exhausted_tree_heading_is_avoided(self):
  s=snapshot({});self.a.exhausted_trees=[{'x':0,'z':2}]
  self.assertTrue(self.a._exhausted_heading(s))

 def test_same_tree_gain_counts_across_control_branches(self):
  s=snapshot({})
  self.assertFalse(self.a._record_tree_gain(s,1))
  self.assertTrue(self.a._record_tree_gain(s,1))
 def test_separate_tree_position_resets_local_count(self):
  s=snapshot({});self.a._record_tree_gain(s,1);s['x']=10
  self.assertFalse(self.a._record_tree_gain(s,1))
if __name__=='__main__':unittest.main()
