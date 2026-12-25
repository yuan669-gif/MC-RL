import unittest
from mc_rl.hunt_sampling import curriculum
from scripts.check_factor_data import audit
from pathlib import Path
import tempfile
import numpy as np
class SamplingTests(unittest.TestCase):
 def test_schedule(self):
  self.assertEqual(curriculum(0),(1.05,0.,False));self.assertEqual(curriculum(160),(1.05,-20.,False));self.assertEqual(curriculum(240),(1.05,20.,False));self.assertEqual(curriculum(320),(2.2,0.,False));self.assertEqual(curriculum(640),(4.,0.,False));self.assertEqual(curriculum(960),(2.2,0.,True))
 def test_coverage_rejects_single_world(self):
  with tempfile.TemporaryDirectory() as td:
   n=180;np.savez(Path(td)/'world_1.npz',range_label=np.arange(n)%3,range_known=np.ones(n,bool),alignment=np.arange(n)%2,sampling=np.tile([1.05,20,0],(n,1)))
   self.assertFalse(audit(td)['passed'])
 def test_coverage_accepts_multiple_worlds(self):
  with tempfile.TemporaryDirectory() as td:
   for k in range(3):
    n=90;np.savez(Path(td)/('world_%d.npz'%k),range_label=np.arange(n)%3,range_known=np.ones(n,bool),alignment=np.arange(n)%2,sampling=np.tile([1.05,20,0],(n,1)))
   self.assertTrue(audit(td)['passed'])
if __name__=='__main__':unittest.main()
