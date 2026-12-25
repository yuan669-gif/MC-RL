import unittest,importlib.util
from pathlib import Path
import numpy as np
from mc_rl.hunt_ground_control import ground_camera,MotionWatchdog
from mc_rl.privileged import GRID_CELLS,grid_index
spec=importlib.util.spec_from_file_location('natural_labels',Path(__file__).resolve().parents[1]/'scripts/collect_natural_hunt_labels.py');labels=importlib.util.module_from_spec(spec);spec.loader.exec_module(labels)
class GroundHuntingTests(unittest.TestCase):
 def test_no_upward_camera(self):self.assertEqual(ground_camera([-8,4],20)[0],0);self.assertEqual(ground_camera([-8,4],0)[0],0)
 def test_existing_skyward_pose_is_repaired(self):self.assertGreater(ground_camera([0,0],-20)[0],0)
 def test_downward_pitch_bounded(self):self.assertEqual(ground_camera([10,0],54)[0],1)
 def test_actual_no_motion_triggers_exit(self):
  w=MotionWatchdog();fired=any(w.update(t,0,0,True) for t in range(45));self.assertTrue(fired)
 def test_real_motion_does_not_trigger_exit(self):
  w=MotionWatchdog();self.assertFalse(any(w.update(t,t*.1,0,True) for t in range(60)))
 def test_occluded_animal_not_positive(self):
  priv=dict(grid=np.ones(GRID_CELLS,np.int8),grid_offset=(0,0,0));entity=dict(name='Cow',dx=3.,dy=0.,dz=0.);self.assertTrue(labels.clear_line(priv,entity));priv['grid'][grid_index(1,1,0)]=3;self.assertFalse(labels.clear_line(priv,entity))
