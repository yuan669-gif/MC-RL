import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_local_verifier import local_crop,proposals,LocalVerifier,LocalGroundingScorer
from mc_rl.hunt_render_grounding import RenderGroundingNet
from train_local_grounding import patch_label,balanced_ids
class LocalTests(unittest.TestCase):
    def test_overlapping_animal_crop_is_never_negative(self):
        mask=np.zeros((64,64),np.uint8);mask[20:30,20:30]=1;box=[20,20,30,30]
        self.assertEqual(patch_label(mask,box,(25/64,25/64)),1);self.assertEqual(patch_label(mask,box,(35/64,25/64)),-1);self.assertEqual(patch_label(mask,box,(55/64,55/64)),0)
    def test_nms_and_zero_heat(self):
        q=np.zeros((32,32));self.assertEqual(proposals(q),[]);q[10,10]=.8;q[10,11]=.7;q[20,20]=.6;self.assertEqual(len(proposals(q)),2)
    def test_edge_crop_shape(self):
        crop=local_crop(np.zeros((64,64,3),np.uint8),(0.,1.));self.assertEqual(crop.shape,(24,24,6))
    def test_base_frozen_and_scores_cannot_exceed_base(self):
        torch.set_num_threads(1);base=RenderGroundingNet().eval();model=LocalGroundingScorer(base,LocalVerifier()).eval();image=torch.randint(0,256,(2,64,64,3),dtype=torch.uint8)
        self.assertTrue(all(not p.requires_grad for p in base.parameters()))
        with torch.no_grad():self.assertTrue(bool((model.scores(image)<=base.scores(image)+1e-6).all()))
    def test_balanced_sampling_keeps_positive_replay(self):
        d=dict(domain=np.array(['natural','natural','flat','flat']),label=np.array([1,0,1,0]),world=np.array(['n','n','f','f']));ids=balanced_ids(d,np.random.default_rng(1),np.ones(4));self.assertEqual(len(ids),64);self.assertEqual(int(d['label'][ids].sum()),32);self.assertEqual(int((d['domain'][ids]=='natural').sum()),48)
if __name__=='__main__':unittest.main()
