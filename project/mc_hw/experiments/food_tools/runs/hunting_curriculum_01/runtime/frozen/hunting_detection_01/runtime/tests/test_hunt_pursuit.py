import unittest
from mc_rl.hunt_pursuit import PursuitController
class PursuitTests(unittest.TestCase):
 def call(self,c,tick=0,kind='animal',center=(.5,.5),ready=False,meat=0.):
  return c.decide(tick,.99,kind,.95,center,ready,0.,meat)
 def test_item_before_attack_never_causes_chase(self):
  c=PursuitController()
  for tick in range(0,2400,8):
   self.assertNotIn(self.call(c,tick,kind='item')[0],('tree_step','hunt_servo','attack'))
 def test_pickup_window_is_temporary_and_success_uses_inventory(self):
  c=PursuitController();self.call(c,0,ready=True);self.assertEqual(self.call(c,8,ready=True)[0],'attack')
  self.call(c,16,kind='item');self.assertEqual(self.call(c,24,kind='item')[0],'tree_step')
  self.assertNotEqual(self.call(c,240,kind='item')[0],'tree_step')
  self.call(c,248,kind='item',meat=1.);self.assertEqual(c.reason,'inventory_gain');self.assertEqual(c.pickup_deadline,-1)
 def test_repeated_aim_with_no_reduction_is_rejected(self):
  c=PursuitController()
  for tick in range(0,64,8):action=self.call(c,tick,center=(.8,.8))[0]
  self.assertNotEqual(action,'hunt_servo');self.assertGreater(c.blocked_until,64)
 def test_both_camera_axes_are_bounded_and_adjust_together(self):
  c=PursuitController();action,yaw,pitch=self.call(c,center=(.8,.8))
  self.assertEqual(action,'hunt_servo');self.assertGreater(yaw,0);self.assertGreater(pitch,0);self.assertLessEqual(yaw,5);self.assertLessEqual(pitch,5)
 def test_uncertain_target_cannot_move_or_attack(self):
  c=PursuitController();action,_,_=c.decide(0,.2,'animal',.99,(.5,.5),True,0.,0.)
  self.assertNotIn(action,('tree_step','attack'))
 def test_dynamic_camera_macro_uses_requested_deltas(self):
  from mc_rl.macros import expand
  action=expand('hunt_servo',dict(pitch=0.,_hunt_dp=2.,_hunt_dy=-3.),8)[0]
  self.assertAlmostEqual(float(action['camera'][0])*8,2.)
  self.assertAlmostEqual(float(action['camera'][1])*8,-3.)
