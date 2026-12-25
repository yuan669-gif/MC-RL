import unittest
import numpy as np
import torch
from mc_rl.hunt_close_factor import FactorNet,supervision,rank_metrics
from scripts.train_close_factor import loss_value
class FactorTests(unittest.TestCase):
 def test_distance_mask(self):
  self.assertFalse(supervision(4,False,False,True)[1])
  self.assertFalse(supervision(4,True,False,False)[1])
  self.assertFalse(supervision(2.9,True,False,True)[1])
  self.assertEqual(supervision(4,True,False,True),(2,True,1,0))
  self.assertEqual(supervision(2,True,True,True),(1,True,1,1))
 def test_all_tasks_rank(self):
  balanced=dict(range_min_recall=.6,approach_recall=.6,stop_recall=.9,alignment_balanced_accuracy=.8,attack_precision=.92,attack_recall=.6,range_support=[20]*3,attack_positive=30)
  collapsed=dict(balanced,approach_recall=.02,range_min_recall=0,attack_precision=.99,attack_recall=.99)
  self.assertGreater(rank_metrics(balanced),rank_metrics(collapsed))
 def test_unknown_has_no_range_gradient(self):
  output={k:torch.randn(2,n,requires_grad=True) for k,n in [('range',3),('alignment',2),('attack',2)]}
  data=(None,None,np.array([0,2]),np.array([False,False]),np.array([0,1]),np.array([0,1]))
  loss=loss_value(output,data,np.array([0,1]));loss.backward()
  self.assertEqual(float(output['range'].grad.abs().sum()),0.)
  self.assertGreater(float(output['alignment'].grad.abs().sum()),0.)
 def test_shapes_and_backward(self):
  torch.set_num_threads(1);net=FactorNet();o=net(torch.zeros(2,4,64,64,3,dtype=torch.uint8),torch.zeros(2,4,4))
  self.assertEqual(tuple(o['range'].shape),(2,3));self.assertEqual(tuple(o['attack'].shape),(2,2));sum(v.sum() for v in o.values()).backward()
if __name__=='__main__':unittest.main()
