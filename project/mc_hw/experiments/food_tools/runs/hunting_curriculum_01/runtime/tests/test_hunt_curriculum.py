import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_curriculum import CurriculumNet,low_action
from collect_hunt_curriculum import ray_labels
from train_hunt_curriculum import gate
class Space:
    def no_op(self):return {'attack':0,'camera':np.zeros(2),'forward':0,'jump':0}
class Env:action_space=Space()
class CurriculumTests(unittest.TestCase):
    def test_camera_can_recover_but_never_look_above_horizon(self):
        state=dict(pitch=1.,hand='wooden_sword',wooden_sword=1)
        a=low_action(Env(),3,state,20,0)
        self.assertEqual(float(a['camera'][0]),-1.)
        state['pitch']=20.;self.assertLess(low_action(Env(),3,state,20,0)['camera'][0],0)
    def test_attack_releases_during_cooldown(self):
        state=dict(pitch=10.,hand='wooden_sword',wooden_sword=1)
        self.assertEqual(low_action(Env(),7,state,20,19)['attack'],0)
        self.assertEqual(low_action(Env(),7,state,40,19)['attack'],1)
    def test_occluded_animal_region_is_not_negative(self):
        obs={};state=dict(yaw=0.,pitch=0.)
        priv=dict(entities=[dict(name='Cow',dx=0.,dy=0.,dz=4.)])
        with patch('collect_hunt_curriculum.snapshot',return_value=state),patch('collect_hunt_curriculum.extract',return_value=priv),patch('collect_hunt_curriculum.animals',return_value={}):
            target,mask,positive=ray_labels(obs)
        self.assertFalse(positive);self.assertFalse(mask.all());self.assertEqual(target.sum(),0)
    def test_only_ray_confirmation_adds_positive(self):
        with patch('collect_hunt_curriculum.snapshot',return_value={}),patch('collect_hunt_curriculum.extract',return_value={'entities':[]}),patch('collect_hunt_curriculum.animals',return_value={1:dict(ray=True,kind='Cow',dx=0.,dy=0.,dz=4.)}),patch('collect_hunt_curriculum.projection',return_value=(.5,.5,4.)),patch('collect_hunt_curriculum.clear_line',return_value=True):
            target,mask,positive=ray_labels({})
        self.assertTrue(positive);self.assertGreater(target.sum(),0);self.assertTrue(mask[target>0].all())
    def test_gate_requires_enough_examples_and_false_positive_control(self):
        m=dict(confirmed_positive_frames=30,background_frames=50,positive_recall=.8,background_false_positive_rate=.05,sample_precision=.9)
        self.assertTrue(gate(m));m['background_false_positive_rate']=.2;self.assertFalse(gate(m))
    def test_numpy_threshold_metrics_can_be_saved_as_json(self):
        import json
        from train_hunt_curriculum import assess
        net=CurriculumNet().eval()
        episode=dict(pov=np.zeros((24,64,64,3),np.uint8),scalars=np.zeros((24,2),np.float32),confirmed=np.arange(24)<8,mask=np.ones((24,16,16),bool))
        metrics=assess(net,[episode],np.float64(.5))
        payload=dict(validation=metrics,passed=gate(metrics))
        self.assertIs(type(payload['passed']),bool)
        self.assertEqual(json.loads(json.dumps(payload))['validation']['confirmed_positive_frames'],8)
    def test_recurrent_state_resumes_equivalently(self):
        torch.set_num_threads(1);torch.manual_seed(1);net=CurriculumNet().eval();x=torch.randint(0,256,(1,4,64,64,3),dtype=torch.uint8);s=torch.zeros(1,4,2)
        with torch.no_grad():
            h,a,_=net(x,s);h1,a1,m=net(x[:,:2],s[:,:2]);h2,a2,_=net(x[:,2:],s[:,2:],m)
        self.assertEqual(tuple(h.shape),(1,4,16,16));torch.testing.assert_close(a,torch.cat([a1,a2],1))
if __name__=='__main__':unittest.main()
