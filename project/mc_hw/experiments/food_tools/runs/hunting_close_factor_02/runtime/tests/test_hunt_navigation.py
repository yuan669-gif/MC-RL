import unittest
import numpy as np
from mc_rl.hunt_navigation import SearchRelocator,relocation_safe
from mc_rl.hunt_detection import select_detection
class NavigationTests(unittest.TestCase):
 def state(self,**kw):
  s=dict(x=0.,y=64.,z=0.,yaw=0.,life=20.,air=300.,damage_recent=0.);s.update(kw);return s
 def start_relocation(self):
  p=SearchRelocator();action=None
  for i in range(21):action=p.decide(self.state(yaw=i*15.),i*8,True)
  self.assertEqual(action,'tree_step');return p
 def test_scan_before_moving(self):
  p=SearchRelocator();self.assertEqual(p.decide(self.state(),0,True),'turn_right')
 def test_full_scan_triggers_bounded_relocation(self):self.assertEqual(self.start_relocation().relocations,1)
 def test_no_displacement_aborts_relocation(self):
  p=self.start_relocation();self.assertEqual(p.decide(self.state(yaw=300.),168,True),'turn_right_big');self.assertEqual(p.reason,'relocation_blocked')
 def test_relocation_distance_is_bounded(self):
  p=self.start_relocation();self.assertEqual(p.decide(self.state(x=2.1,yaw=300.),166,True),'turn_right');self.assertEqual(p.reason,'relocation_completed')
 def test_water_heading_not_used_for_relocation(self):
  image=np.zeros((64,64,3),np.uint8);image[:,:,2]=200;self.assertFalse(relocation_safe(image,self.state()))
 def test_verifier_probability_affects_target_selection(self):
  a=dict(kind='animal',confidence=.9,verifier_probability=.3);b=dict(kind='animal',confidence=.8,verifier_probability=.95);self.assertIs(select_detection([a,b],False),b)
