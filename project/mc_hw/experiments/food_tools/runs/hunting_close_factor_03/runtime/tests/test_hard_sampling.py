import unittest
from mc_rl.hunt_hard_sampling import curriculum
class HardSamplingTests(unittest.TestCase):
 def test_distances_and_offsets(self):
  self.assertEqual([curriculum(t)[0] for t in [0,360,720,1080]],[1.05,2.2,3.,3.5])
  self.assertEqual([curriculum(t)[1] for t in [120,160,200,240,280,320]],[-10.,0.,10.,-5.,0.,5.])
  self.assertFalse(curriculum(1439)[2]);self.assertTrue(curriculum(1440)[2])
if __name__=='__main__':unittest.main()
