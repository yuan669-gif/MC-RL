import unittest
from unittest.mock import Mock
import numpy as np
from mc_rl.skill_chain import SkillChainAgent
from mc_rl.models import ActorCritic
from mc_rl.features import vector_size,snapshot
from mc_rl.macros import NUM_MACROS
from mc_rl.mock_env import MockSurviveEnv
class SkillChainTests(unittest.TestCase):
 def setUp(self):
  import torch;torch.set_num_threads(1)
  m=ActorCritic(vector_size(),NUM_MACROS,arch='mlp')
  self.agent=SkillChainAgent(m,m)
 def test_inventory_recipe_chain_creates_both_tools_before_survival(self):
  env=MockSurviveEnv(seed=1,action_repeat=8,privileged=False);obs=env.reset()
  env.inv['log']=3;obs=env._obs()
  for _ in range(150):
   obs,_,done,info=env.step(self.agent(obs,env))
   if self.agent.phase=='survival':break
  self.assertGreaterEqual(env.inv['wooden_sword'],1)
  self.assertGreaterEqual(env.inv['wooden_pickaxe'],1)
  self.assertEqual(self.agent.phase,'survival')
  self.assertIn('craft_table',self.agent.macros)
  self.assertIn('place_table',self.agent.macros)
 def test_wood_phase_cannot_choose_dig_or_wait(self):
  env=MockSurviveEnv(seed=2,privileged=False);obs=env.reset()
  actions=[]
  for _ in range(120):
   a=self.agent(obs,env);obs,_,_,_=env.step(a)
  self.assertNotIn('dig_down',self.agent.macros)
  self.assertNotIn('sneak',self.agent.macros)
 def test_fine_camera_controls_keep_five_degree_total_rotation(self):
  from mc_rl.macros import expand
  state={'pitch':0}
  for repeat in (1,8):
   self.assertAlmostEqual(float(expand('aim_left',state,repeat)[0]['camera'][1])*repeat,-5.)
   self.assertAlmostEqual(float(expand('aim_up',state,repeat)[0]['camera'][0])*repeat,-5.)
 def test_new_environment_resets_phase_and_inventory_counter(self):
  self.agent.phase='survival';self.agent.collected_logs=20
  env=MockSurviveEnv(seed=5,privileged=False)
  self.agent(env.reset(),env)
  self.assertEqual(self.agent.phase,'wood')
  self.assertEqual(self.agent.collected_logs,0)
if __name__=='__main__':unittest.main()
