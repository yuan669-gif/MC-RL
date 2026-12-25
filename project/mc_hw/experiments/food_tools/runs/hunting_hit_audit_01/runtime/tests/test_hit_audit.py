import unittest,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('hit_audit',Path(__file__).resolve().parents[1]/'scripts/audit_natural_hits.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class HitAuditTests(unittest.TestCase):
 def test_same_ray_target_health_drop_associated(self):
  e=dict(tick=100,ray_target_token=1,associated_health_loss=0.);drops=m.associate_drop([e],{1:dict(health=10.)},{1:dict(health=6.)},102);self.assertEqual(e['associated_health_loss'],4.);self.assertEqual(len(drops),1)
 def test_disappearance_not_counted_as_kill(self):
  e=dict(tick=100,ray_target_token=1,associated_health_loss=0.);self.assertEqual(m.associate_drop([e],{1:dict(health=10.)},{},102),[]);self.assertEqual(e['associated_health_loss'],0.)
 def test_unrelated_animal_health_drop_not_associated(self):
  e=dict(tick=100,ray_target_token=1,associated_health_loss=0.);self.assertEqual(m.associate_drop([e],{2:dict(health=10.)},{2:dict(health=6.)},102),[])
