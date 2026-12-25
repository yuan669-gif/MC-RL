import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from collect_hunt_evidence import labels
class EvidenceLabelTests(unittest.TestCase):
 def test_near_animal_at_side_is_not_attack_positive(self):
  visible,ready,kind=labels(dict(yaw=0.,pitch=0.),dict(entities=[dict(name='Cow',dx=2.,dy=0.,dz=0.)],ray=None))
  self.assertEqual(ready,0.);self.assertEqual(visible,0.);self.assertEqual(kind,'near_misaligned')
 def test_visible_near_animal_without_ray_hit_stays_negative(self):
  visible,ready,kind=labels(dict(yaw=0.,pitch=15.),dict(entities=[dict(name='Cow',dx=0.,dy=0.,dz=2.5)],ray=None))
  self.assertEqual(visible,1.);self.assertEqual(ready,0.)
 def test_only_ray_confirmed_in_range_target_is_positive(self):
  visible,ready,kind=labels(dict(yaw=0.,pitch=0.),dict(entities=[],ray=dict(hit='entity',type='Cow',distance=2.)))
  self.assertEqual(ready,1.);self.assertEqual(visible,1.)
 def test_empty_scene_is_visibility_negative(self):
  self.assertEqual(labels(dict(yaw=0.,pitch=0.),dict(entities=[],ray=None)),(0.,0.,'empty'))
