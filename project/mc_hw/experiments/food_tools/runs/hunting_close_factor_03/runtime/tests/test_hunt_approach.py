import unittest
import numpy as np
import torch
from mc_rl.hunt_approach import simplify_labels,APPROACH_IDS
from mc_rl.hunting import HuntingAgent,ACTIONS
class ApproachTests(unittest.TestCase):
 def test_direction_preserved_when_merging_actions(self):
  actual=simplify_labels([0,1,3,4,5,6,7,8,9,9,10],[0,0,0,0,0,0,0,0,20,-20,0])
  self.assertEqual(actual.tolist(),[0,0,3,4,3,4,7,8,7,8,10])
 def test_frozen_readiness_controls_attack_independent_of_actor_logits(self):
  from mc_rl.skill_chain import load_skill_agent
  from mc_rl.features import vector_size,snapshot
  from mc_rl.mock_env import MockSurviveEnv
  from pathlib import Path
  agent=load_skill_agent(str(Path(__file__).resolve().parents[1]/'frozen/bc_wood_safety/skills.pt'));agent.__class__=HuntingAgent;agent.reset();agent.simplified_approach=True;agent.hunt_threshold=.35
  class Net(torch.nn.Module):
   vec_dim=vector_size();confidence=-100.
   def forward(self,pov,vec):
    logits=torch.zeros(1,len(ACTIONS));logits[0,0]=1;logits[0,6]=100
    return logits,torch.tensor([[0.,100.,0.,0.]]),torch.tensor([self.confidence])
  agent.hunt_net=Net();agent.hunt_ready_net=Net();agent._movement_safety=lambda action,*args:action
  obs=MockSurviveEnv(seed=1).reset();state=snapshot(obs,agent.mem)
  action=agent._food_action(obs,state,set(ACTIONS));self.assertIn(ACTIONS.index(action),APPROACH_IDS)
  agent.hunt_ready_net.confidence=100.
  self.assertEqual(agent._food_action(obs,state,set(ACTIONS)),'attack')
