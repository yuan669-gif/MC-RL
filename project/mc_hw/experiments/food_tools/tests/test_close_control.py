import unittest,torch
from mc_rl.hunt_close_net import CloseNet,action_label
class CloseTests(unittest.TestCase):
 def test_close_off_axis_stops_instead_of_crossing_animal(self):
  self.assertEqual(action_label(.5,False),1);self.assertEqual(action_label(5.,False,False),1);self.assertEqual(action_label(5.,False,True),0);self.assertEqual(action_label(2.,True),2)
 def test_sequence_has_only_rgb_and_visual_scalars(self):
  torch.set_num_threads(1);net=CloseNet();x=torch.zeros(2,4,64,64,3,dtype=torch.uint8);s=torch.zeros(2,4,4);logits=net(x,s);self.assertEqual(tuple(logits.shape),(2,3));torch.nn.functional.cross_entropy(logits,torch.tensor([1,2])).backward();self.assertTrue(torch.isfinite(logits).all())
if __name__=='__main__':unittest.main()
