import unittest,math
import torch
from mc_rl.hunt_spatial import projection,spatial_action,SpatialHuntNet
class SpatialTests(unittest.TestCase):
 def test_ray_aligned_body_projects_to_screen_center(self):
  height=.65;distance=3.;pitch=math.degrees(math.atan2(1.62-height,distance))
  x,y,d=projection(dict(name='Cow',dx=0.,dy=0.,dz=distance),dict(yaw=0.,pitch=pitch))
  self.assertAlmostEqual(x,.5);self.assertAlmostEqual(y,.5);self.assertEqual(d,3.)
 def test_positive_world_x_projects_left_when_facing_south(self):
  self.assertLess(projection(dict(name='Cow',dx=1.,dy=0.,dz=3.),dict(yaw=0.,pitch=0.))[0],.5)
  self.assertIsNone(projection(dict(name='Cow',dx=0.,dy=0.,dz=-3.),dict(yaw=0.,pitch=0.)))
 def test_alignment_precedes_attack_and_forward(self):
  self.assertEqual(spatial_action((.8,.5),2.,True),'aim_right')
  self.assertEqual(spatial_action((.5,.8),2.,True),'aim_down')
  self.assertEqual(spatial_action((.5,.5),2.,True),'attack')
  self.assertEqual(spatial_action((.5,.5),4.,False),'tree_step')
  self.assertEqual(spatial_action((.5,.5),1.,False),'noop')
  self.assertEqual(spatial_action((.5,.5),1.,True,'item'),'tree_step')
 def test_localization_heatmap_shape(self):
  torch.set_num_threads(1);out=SpatialHuntNet()(torch.zeros(2,64,64,3,dtype=torch.uint8))
  self.assertEqual(out['heat'].shape,(2,256));self.assertEqual(out['kind'].shape,(2,2))

class CameraCalibrationTests(unittest.TestCase):
 def test_projection_matches_observed_pig_center(self):
  point=projection(dict(name='Pig',dx=2.293543815612793,dy=0.,dz=2.546280860900879),dict(yaw=-14.097015,pitch=5.3520565))
  self.assertAlmostEqual(point[0],97/256,delta=.025)
  self.assertAlmostEqual(point[1],146/256,delta=.025)
