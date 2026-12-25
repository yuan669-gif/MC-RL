import json,sys,unittest
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_render_grounding import RenderGroundingNet,render_mask
from train_render_grounding import loss_value,metrics
class RenderGroundingTests(unittest.TestCase):
    def test_zero_feature_never_has_default_high_confidence(self):
        heat=torch.full((2,32,32),100.);presence=torch.full((2,),100.);energy=torch.zeros(2,32,32)
        self.assertEqual(float(RenderGroundingNet.confidence(heat,presence,energy).max()),0.)
    def test_mask_follows_real_pixels_not_center(self):
        b=np.zeros((64,64,3),np.uint8);a=b.copy();a[13:23,45:53]=[220,110,110];mask,report=render_mask(b,a,b)
        self.assertEqual(report['box'],[45,13,53,23]);self.assertEqual(int(mask[30:35,30:35].sum()),0)
    def test_moving_background_is_not_animal_mask(self):
        b=np.zeros((64,64,3),np.uint8);a=b.copy();c=b.copy();a[4:20,4:20]=100;c[4:20,4:20]=100
        mask,_=render_mask(b,a,c);self.assertIsNone(mask)
    def test_localization_counts_wrong_peak_as_error(self):
        e=dict(world='1',stage='flat',present=np.array([True,False]),boxes=np.array([[40,40,50,50],[-1,-1,-1,-1]]));q=np.zeros((2,32,32));q[0,2,2]=.9;q[1,2,2]=.9;m=metrics([(e,q)],np.float64(.5));self.assertEqual(m['true_positive'],0);self.assertEqual(m['false_positive'],2);json.dumps(m)
    def test_real_training_update_and_loss_are_finite(self):
        torch.set_num_threads(1);net=RenderGroundingNet();images=torch.randint(0,256,(4,64,64,3),dtype=torch.uint8);mask=torch.zeros(4,64,64);mask[:2,20:30,40:50]=1;truth=torch.tensor([1,1,0,0]);heat,presence,energy=net(images);loss=loss_value(heat,presence,mask,truth);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertGreater(float(net.heat.weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
