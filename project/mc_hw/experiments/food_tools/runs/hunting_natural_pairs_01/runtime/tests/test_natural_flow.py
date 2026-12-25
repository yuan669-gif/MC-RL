import unittest,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('natural',Path(__file__).resolve().parents[1]/'scripts/eval_detection_natural.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class NaturalFlowTests(unittest.TestCase):
 def row(self,**kw):
  x=dict(tools_complete=True,food_stage_entered=True,meat_gained=1,hunting_attacks=3,food_restored=0,eating_opportunity_ticks=0);x.update(kw);return x
 def test_full_food_not_eating_failure(self):self.assertEqual(m.classify_flow(self.row()),'meat_obtained_no_eating_opportunity')
 def test_tools_failure_not_hunting_failure(self):self.assertEqual(m.classify_flow(self.row(tools_complete=False)),'tools_not_completed')
 def test_eating_requires_observed_restoration(self):self.assertEqual(m.classify_flow(self.row(food_restored=3)),'meat_obtained_and_eaten')
