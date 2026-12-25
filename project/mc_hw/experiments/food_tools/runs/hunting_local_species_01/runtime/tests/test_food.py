import unittest
from unittest.mock import Mock
from mc_rl.models import ActorCritic
from mc_rl.features import snapshot,vector_size
from mc_rl.macros import NUM_MACROS
from mc_rl.skill_chain import SkillChainAgent
class FoodTests(unittest.TestCase):
 def setUp(self):
  m=ActorCritic(vector_size(),NUM_MACROS,arch='mlp')
  self.a=SkillChainAgent(m,m);self.a.food_model=m
  self.s=snapshot({});self.a.phase='survival'
 def test_equip_then_eat_and_stop_when_full(self):
  self.s.update(food=15,meat=1,beef=1)
  self.assertEqual(self.a.choose({},self.s),'equip_meat')
  self.s['hand']='beef'
  self.assertEqual(self.a.choose({},self.s),'eat')
  self.s['food']=18
  self.assertEqual(self.a.choose({},self.s),'eat')
  self.s['food']=20;self.a._policy=Mock(return_value='forward')
  self.a.choose({},self.s);self.assertFalse(self.a.eating)
 def test_daytime_hunts_instead_of_sheltering(self):
  self.a.mem.ticks=6000;self.s.update(wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword')
  self.a._policy=Mock(return_value='attack')
  self.assertEqual(self.a.choose({},self.s),'attack')
  self.assertIs(self.a._policy.call_args[0][0],self.a.food_model)
 def test_night_and_low_health_use_survival(self):
  self.a._policy=Mock(return_value='sneak')
  self.a.mem.ticks=12000
  self.a.choose({},self.s)
  self.assertIs(self.a._policy.call_args[0][0],self.a.survival_model)
  self.a.mem.ticks=100;self.s['life']=6
  self.a.choose({},self.s)
  self.assertIs(self.a._policy.call_args[0][0],self.a.survival_model)
 def test_air_takes_priority_over_food(self):
  self.s.update(air=50,food=10,meat=1,beef=1)
  self.assertEqual(self.a.choose({},self.s),'forward_jump')

 def test_completed_tools_start_food(self):
  self.s.update(wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword')
  self.a.phase='craft';self.a._policy=Mock(return_value='forward')
  self.assertEqual(self.a.choose({},self.s),'forward')
  self.assertEqual(self.a.phase,'food')
 def test_food_returns_to_crafting_after_inventory_goal(self):
  self.a.phase='food';self.a.food_start=0;self.a.food_resume='craft'
  self.a.mem.table_pos=(0,64,1)
  self.s.update(meat=2,beef=2,wooden_sword=1,stick=3,planks=3,table_near=1)
  self.assertEqual(self.a.choose({},self.s),'craft_pickaxe')
  self.assertTrue(self.a.food_finished)
 def test_food_timeout_returns_to_survival_at_deadline(self):
  self.a.phase='food';self.a.food_start=8000;self.a.food_resume='wood'
  self.a.mem.ticks=11000;self.a._policy=Mock(return_value='sneak')
  self.a.choose({},self.s)
  self.assertTrue(self.a.food_finished)

 def test_no_sword_never_forces_food(self):
  self.a.mem.ticks=6500;self.a.phase='wood';self.a._policy=Mock(return_value='forward')
  self.a.choose({},self.s)
  self.assertEqual(self.a.phase,'wood')
 def test_out_of_reach_attack_advances(self):
  import torch
  self.a._policy=Mock(return_value='attack')
  self.a.attack_gate=Mock(return_value=torch.tensor([[-20.]]))
  self.assertEqual(self.a._food_action({},self.s,{'attack','forward'}),'forward')
