import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_quality import assess
from mc_rl.hunting import ACTIONS
from train_hunting_components import calibrate
class QualityTests(unittest.TestCase):
 def test_unsuccessful_pickup_cannot_enter_training(self):
  labels=[ACTIONS.index('forward')]*20
  self.assertFalse(assess(labels,'pickup',0)['accepted'])
  self.assertTrue(assess(labels,'pickup',1)['accepted'])
 def test_turn_loop_rejected_even_with_meat(self):
  labels=[ACTIONS.index('turn_right')]*13+[ACTIONS.index('forward')]
  self.assertIn('continuous_turning',assess(labels,'animal',1)['reasons'])
 def test_search_needs_no_meat_but_is_bounded(self):
  self.assertTrue(assess([0,3,3,3,0],'search',0)['accepted'])
 def test_no_valid_classifier_never_gets_fake_threshold(self):
  gate=calibrate([.5,.5,.5,.5],[1,1,0,0]);self.assertFalse(gate['passed']);self.assertIsNone(gate['threshold'])
 def test_classifier_requires_recall_as_well_as_precision(self):
  gate=calibrate([.9,.9,.1,.1],[1,1,0,0]);self.assertTrue(gate['passed']);self.assertEqual(gate['precision'],1.);self.assertEqual(gate['recall'],1.)
