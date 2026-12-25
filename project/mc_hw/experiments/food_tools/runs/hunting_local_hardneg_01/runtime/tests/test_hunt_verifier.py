import unittest
import numpy as np,torch
from torch import nn
from mc_rl.hunt_verifier import CandidateVerifier,candidate_crop,VerifiedDetector
class FixedBase(nn.Module):
 def forward(self,image):
  result=torch.full((len(image),2,16,16),-20.);result[:,0,8,8]=5.;return result
class FixedVerifier(nn.Module):
 def __init__(self,value):super().__init__();self.value=value
 def forward(self,image):return torch.full((len(image),),self.value)
class VerifierTests(unittest.TestCase):
 def test_border_crop_shape(self):
  x=candidate_crop(np.zeros((64,64,3),np.uint8),(0.,0.));self.assertEqual(x.shape,(32,32,6))
 def test_background_rejected(self):
  d=VerifiedDetector(FixedBase(),FixedVerifier(-10.),.8);self.assertEqual(d.locate(np.zeros((64,64,3),np.uint8),[.5,.5]),[]);self.assertEqual(d.stats['rejected'],1)
 def test_animal_accepted(self):
  d=VerifiedDetector(FixedBase(),FixedVerifier(10.),.8);r=d.locate(np.zeros((64,64,3),np.uint8),[.5,.5]);self.assertEqual(r[0]['kind'],'animal')
 def test_classifier_output(self):
  torch.set_num_threads(1);self.assertEqual(tuple(CandidateVerifier()(torch.zeros(2,32,32,6,dtype=torch.uint8)).shape),(2,))
