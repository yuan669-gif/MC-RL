import unittest,importlib.util
from pathlib import Path
import numpy as np
from mc_rl.privileged import GRID_CELLS,grid_index
def module(name,file):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/'scripts'/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
collector=module('repaired_labels','collect_natural_hunt_labels.py');trainer=module('repaired_training','train_hunt_detector.py')
class LabelRepairTests(unittest.TestCase):
 def priv(self):return dict(grid=np.ones(GRID_CELLS,np.int8),grid_offset=(0,0,0),entities=[dict(name='Cow',dx=0.,dy=0.,dz=3.)])
 def test_visible_head_retained_when_body_center_blocked(self):
  p=self.priv();p['grid'][grid_index(0,0,2)]=3;self.assertFalse(collector.clear_line(p,p['entities'][0]));centers,valid,known,mask=collector.labels(dict(yaw=0,pitch=0),p);self.assertTrue(valid[0].any())
 def test_occlusion_is_ignored_not_forced_background(self):
  p=self.priv()
  for y in range(3):p['grid'][grid_index(0,y,1)]=3
  centers,valid,known,mask=collector.labels(dict(yaw=0,pitch=0),p);self.assertFalse(valid[0].any());self.assertTrue((~mask[0]).any());self.assertTrue(mask[0].any())
 def test_predictions_in_unknown_region_not_false_positives(self):
  prob=np.zeros((1,2,16,16));prob[0,0,10,8]=.9;mask=np.ones((1,2,16,16),bool);mask[0,0,10,8]=False;data=dict(known=np.array([[True,False]]),centers=[[[],[]]],pixel_known=mask);r=trainer.measure(prob,data,0,.5);self.assertEqual(r['detections'],0)
