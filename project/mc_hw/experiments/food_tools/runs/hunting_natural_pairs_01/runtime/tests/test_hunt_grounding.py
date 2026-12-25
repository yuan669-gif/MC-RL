import sys,unittest,json
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_grounding import GroundingNet
from mc_rl.hunt_curriculum import CurriculumNet
from train_hunt_grounding import assess,gate
class GroundingTests(unittest.TestCase):
    def test_initialization_matches_joint_visual_branch(self):
        torch.manual_seed(20261201);joint=CurriculumNet().eval()
        torch.manual_seed(20261201);single=GroundingNet().eval()
        image=torch.randint(0,256,(2,64,64,3),dtype=torch.uint8)
        with torch.no_grad():expected,_,_=joint(image[:,None],torch.zeros(2,1,2));actual=single(image)
        torch.testing.assert_close(expected[:,0],actual)
        self.assertFalse(any('actions' in n or 'memory' in n for n,_ in single.named_parameters()))
    def test_metrics_do_not_need_actions_or_scalars_and_are_json_serializable(self):
        net=GroundingNet().eval();e=dict(pov=np.zeros((24,64,64,3),np.uint8),confirmed=np.arange(24)<8,mask=np.ones((24,16,16),bool))
        metrics=assess(net,[e],np.float64(.5));json.dumps(dict(metrics=metrics,passed=gate(metrics)))
        self.assertEqual(metrics['confirmed_positive_frames'],8)
    def test_ignored_labels_have_no_gradient(self):
        logits=torch.zeros(2,16,16,requires_grad=True);target=torch.zeros_like(logits);mask=torch.ones_like(logits,dtype=torch.bool);mask[:,5:9,5:9]=False
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')[mask].mean();loss.backward();self.assertEqual(float(logits.grad[:,5:9,5:9].abs().sum()),0.)
if __name__=='__main__':unittest.main()
