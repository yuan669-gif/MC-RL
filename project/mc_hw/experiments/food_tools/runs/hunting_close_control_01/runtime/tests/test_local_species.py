import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mc_rl.hunt_local_species import SpeciesVerifier,SpeciesScorer,fuse
from mc_rl.hunt_local_verifier import LocalVerifier,proposals
from mc_rl.hunt_render_grounding import RenderGroundingNet
from train_local_species import sample
class SpeciesTests(unittest.TestCase):
    def test_species_initialization_preserves_old_animal_probability(self):
        torch.set_num_threads(1);old=LocalVerifier().eval();new=SpeciesVerifier(old.state_dict()).eval();x=torch.randint(0,256,(4,24,24,6),dtype=torch.uint8)
        with torch.no_grad():torch.testing.assert_close(new(x).softmax(-1)[:,1:].sum(-1),old(x).sigmoid())
    def test_weak_base_no_longer_forces_low_final_score(self):
        self.assertGreater(fuse(.01,.9,.25),fuse(.01,.9,1.));self.assertEqual(fuse(0.,1.,0.),0.)
    def test_low_score_candidate_is_covered_without_zero_proposals(self):
        q=np.zeros((32,32));q[10,10]=.01;self.assertEqual(proposals(q),[]);self.assertEqual(len(proposals(q,16,.005)),1)
    def test_class_and_domain_sampling_balance(self):
        d=dict(domain=np.array(['natural']*3+['flat']*3),label=np.array([0,1,2,0,1,2]),world=np.array(['n']*3+['f']*3));ids=sample(d,np.random.default_rng(1),np.ones((6,3))/3);self.assertEqual(np.bincount(d['label'][ids]).tolist(),[32,16,16]);self.assertEqual(int((d['domain'][ids]=='natural').sum()),48)
    def test_zero_evidence_no_candidates_even_with_high_local_bias(self):
        class Empty(torch.nn.Module):
            def scores(self,x):return torch.zeros(len(x),32,32)
        net=SpeciesScorer(Empty(),SpeciesVerifier(),alpha=0.).eval()
        with torch.no_grad():self.assertEqual(float(net.scores(torch.zeros(2,64,64,3,dtype=torch.uint8)).max()),0.)
if __name__=='__main__':unittest.main()
