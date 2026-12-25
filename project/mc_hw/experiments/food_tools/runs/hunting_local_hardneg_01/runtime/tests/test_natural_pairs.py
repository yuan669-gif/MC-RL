import sys,json,unittest,tempfile
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_natural_pairs import pair_loss,paired_data,selection_rank,sample_pairs
class NaturalPairTests(unittest.TestCase):
    def test_pair_loss_requires_animal_to_exceed_same_background(self):
        mask=torch.zeros(2,64,64);mask[:,20:30,20:30]=1;a=torch.ones(2,32,32)*3;b=-a;p=torch.ones(2)*3
        self.assertLess(float(pair_loss(a,b,p,-p,mask)),float(pair_loss(b,a,-p,p,mask)))
    def test_pair_gradient_suppresses_matched_background(self):
        a=torch.zeros(1,32,32,requires_grad=True);b=torch.zeros_like(a,requires_grad=True);p=torch.zeros(1,requires_grad=True);q=torch.zeros(1,requires_grad=True);mask=torch.zeros(1,64,64);mask[:,20:30,20:30]=1
        pair_loss(a,b,p,q,mask).backward();self.assertLess(float(a.grad.sum()),0);self.assertGreater(float(b.grad.sum()),0)
    def test_total_abstention_never_beats_real_detections(self):
        def m(r,p,fp,tp):return dict(recall=r,precision=p,background_false_positive_rate=fp,true_positive=tp,positive_samples=100,negative_samples=100)
        empty=m(0,0,0,0);found=m(.3,.25,.7,30);stages=['flat','clutter','slope','natural'];self.assertGreater(selection_rank(found,{s:found for s in stages}),selection_rank(empty,{s:empty for s in stages}));json.dumps(selection_rank(found,{s:found for s in stages}))
    def test_pair_metadata_joins_same_pose_and_rejects_bad_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'world_1.npz';meta=[dict(pose=2,kind='cow'),dict(pose=1,kind='empty'),dict(pose=2,kind='empty')];(Path(folder)/'metadata_1.json').write_text(json.dumps(meta));mask=np.zeros((3,64,64),np.uint8);mask[0,3:6,3:6]=1;images=np.zeros((3,64,64,3),np.uint8);images[2]=20;e=dict(path=str(path),world='world_1',stage='natural',pov=images,mask=mask,present=np.array([True,False,False]));pairs=paired_data([e]);self.assertEqual(int(pairs['background'][0,0,0,0]),20);e['present'][2]=True
            with self.assertRaises(ValueError):paired_data([e])
    def test_natural_replay_sampling_ratio(self):
        p=dict(domain=np.array(['natural']*3+['flat','slope','clutter']),world=np.array(['n1','n2','n3','f','s','c']));ids=sample_pairs(p,np.random.default_rng(1));self.assertEqual(int((p['domain'][ids]=='natural').sum()),16);self.assertEqual(len(ids),24)
if __name__=='__main__':unittest.main()
