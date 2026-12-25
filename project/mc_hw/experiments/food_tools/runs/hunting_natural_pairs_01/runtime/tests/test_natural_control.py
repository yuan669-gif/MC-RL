import unittest,math
from mc_rl.hunt_natural_control import CenterFilter,ApproachGate,attack_centered
class NaturalControlTests(unittest.TestCase):
 def test_wide_band_allows_approach_but_not_attack(self):
  gate=ApproachGate();self.assertTrue(gate.update((.60,.62)));self.assertFalse(attack_centered((.60,.62)))
 def test_hysteresis_resists_boundary_jitter(self):
  gate=ApproachGate();self.assertTrue(gate.update((.60,.60)));self.assertTrue(gate.update((.64,.67)));self.assertFalse(gate.update((.68,.67)))
 def test_outside_band_cannot_start_approach(self):self.assertFalse(ApproachGate().update((.70,.5)))
 def test_camera_motion_not_smoothed_as_target_motion(self):
  f=CenterFilter();c=(.6,.55);f.update(c,0,0,0);scale=2*math.tan(math.radians(65));yaw=math.degrees(math.atan(.1*scale));pitch=math.degrees(math.atan(.05*scale));next_c=(.5+math.tan(math.radians(yaw-5))/scale,.5+math.tan(math.radians(pitch-3))/scale);actual=f.update(next_c,5,3,8);self.assertAlmostEqual(actual[0],next_c[0],places=6);self.assertAlmostEqual(actual[1],next_c[1],places=6)
 def test_small_noise_is_smoothed(self):
  f=CenterFilter();f.update((.5,.5),0,0,0);center=f.update((.55,.5),0,0,8);self.assertGreater(center[0],.5);self.assertLess(center[0],.55)
 def test_attack_precision_not_relaxed(self):self.assertFalse(attack_centered((.56,.5)));self.assertTrue(attack_centered((.54,.55)))
