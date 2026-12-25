import unittest
from types import SimpleNamespace
from mc_rl.hunt_guard import HuntEvidenceGuard
class GuardTests(unittest.TestCase):
 def test_phase_and_expired_memory_cannot_allow_blind_forward(self):
  guard=HuntEvidenceGuard();tracker=SimpleNamespace(pitch=0.)
  for tick in range(0,2400,8):
   self.assertNotIn(guard.decide('forward',False,False,tick,tracker),('forward','forward_jump'))
 def test_visibility_requires_two_current_observations_and_resets(self):
  guard=HuntEvidenceGuard();t=SimpleNamespace(pitch=0.)
  self.assertNotEqual(guard.decide('forward',True,False,0,t),'forward')
  self.assertEqual(guard.decide('forward',True,False,8,t),'forward')
  self.assertNotEqual(guard.decide('forward',False,False,16,t),'forward')
 def test_ready_without_visible_target_cannot_attack_or_refresh_memory(self):
  guard=HuntEvidenceGuard();t=SimpleNamespace(pitch=0.)
  for tick in (0,8,16,24):self.assertNotEqual(guard.decide('attack',False,True,tick,t),'attack')
  self.assertEqual(guard.last_attack,-1000)
 def test_attack_confirmation_and_cooldown(self):
  guard=HuntEvidenceGuard();t=SimpleNamespace(pitch=0.)
  self.assertNotEqual(guard.decide('attack',True,True,0,t),'attack')
  self.assertEqual(guard.decide('attack',True,True,8,t),'attack')
  self.assertNotEqual(guard.decide('attack',True,True,16,t),'attack')
  self.assertEqual(guard.decide('attack',True,True,24,t),'attack')
