import unittest
import numpy as np
import torch
from mc_rl.hunting import HuntNet,HuntingAgent,ACTIONS,load_hunting_agent
from pathlib import Path
class HuntingTests(unittest.TestCase):
 def test_temporal_order_and_no_cross_episode_state(self):
  torch.set_num_threads(1);torch.manual_seed(5);net=HuntNet(12).eval()
  pov=torch.randint(0,256,(2,8,64,64,3),dtype=torch.uint8);vec=torch.randn(2,8,12)
  a,p,r=net(pov,vec);b,_,_=net(pov.flip(1),vec.flip(1))
  self.assertEqual(a.shape,(2,len(ACTIONS)));self.assertEqual(p.shape,(2,4));self.assertEqual(r.shape,(2,))
  self.assertFalse(torch.allclose(a,b));self.assertTrue(torch.allclose(a,net(pov,vec)[0]))
 def test_attack_gate_and_inventory_success(self):
  from mc_rl.features import vector_size
  from mc_rl.skill_chain import load_skill_agent
  root=Path(__file__).resolve().parents[1];agent=load_skill_agent(str(root/'frozen/bc_wood_safety/skills.pt'))
  agent.__class__=HuntingAgent;agent.reset();agent.hunt_threshold=.7
  class Fake(torch.nn.Module):
   vec_dim=vector_size()
   def forward(self,pov,vec):
    logits=torch.zeros(1,len(ACTIONS));logits[0,-1]=100
    return logits,torch.tensor([[0.,0.,100.,0.]]),torch.tensor([-100.])
  agent.hunt_net=Fake()
  from mc_rl.mock_env import MockSurviveEnv
  from mc_rl.features import snapshot
  env=MockSurviveEnv(seed=1);obs=env.reset();state=snapshot(obs,agent.mem)
  action=agent._food_action(obs,state,set(ACTIONS));self.assertNotEqual(action,'attack');self.assertFalse(agent.hunt_events)
  state['meat']+=1;agent._food_action(obs,state,set(ACTIONS));self.assertEqual(agent.hunt_events[-1]['event'],'meat_acquired')
  agent.reset();self.assertEqual(len(agent.hunt_frames),0);self.assertFalse(agent.hunt_events)
if __name__=='__main__':unittest.main()
