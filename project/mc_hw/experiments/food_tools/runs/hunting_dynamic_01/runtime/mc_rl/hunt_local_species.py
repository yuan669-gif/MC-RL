"""More candidate coverage, species-aware local RGB classification, calibrated score fusion."""
import math,numpy as np,torch
from torch import nn
from mc_rl.hunt_local_verifier import LocalVerifier,local_crop,proposals
from mc_rl.hunt_render_grounding import RenderGroundingNet

class SpeciesVerifier(nn.Module):
    def __init__(self,parent_state=None):
        super().__init__();old=LocalVerifier()
        if parent_state is not None:old.load_state_dict(parent_state)
        self.features=old.net[:9];self.pool=old.net[9:13];self.kind=nn.Linear(64,3)
        # Preserve old P(animal) exactly at initialization, splitting animal mass equally.
        with torch.no_grad():
            self.kind.weight[0].zero_();self.kind.bias[0]=0
            for k in (1,2):self.kind.weight[k].copy_(old.net[13].weight[0]);self.kind.bias[k]=old.net[13].bias[0]-math.log(2.)
    def forward(self,crops):return self.kind(self.pool(self.features(crops.permute(0,3,1,2).float()/255.)))

def animal_probability(verifier,crops):
    logits=verifier(crops)
    return logits.softmax(-1)[:,1:].sum(-1) if logits.ndim==2 else logits.sigmoid()

def fuse(base,local,alpha):
    if not 0<=alpha<=1:raise ValueError('Prior exponent must be in [0,1]')
    return 0. if base<=0 else float(local)*float(base)**float(alpha)

class SpeciesScorer(nn.Module):
    def __init__(self,base,verifier,alpha=.25):
        super().__init__();self.base=base;self.verifier=verifier;self.alpha=alpha
        for p in self.base.parameters():p.requires_grad_(False)
    def cache(self,images):
        with torch.no_grad():heat=self.base.scores(images).cpu().numpy()
        raw=images.cpu().numpy();rows=[];crops=[]
        for j,q in enumerate(heat):
            for candidate in proposals(q,limit=16,minimum=.005):rows.append((j,candidate));crops.append(local_crop(raw[j],candidate['center']))
        probability=[]
        with torch.no_grad():
            for start in range(0,len(crops),256):probability.extend(animal_probability(self.verifier,torch.as_tensor(np.stack(crops[start:start+256]))).tolist())
        return (len(images),rows,probability)
    @staticmethod
    def from_cache(cache,alpha):
        n,rows,probability=cache;out=np.zeros((n,32,32),np.float32)
        for (j,c),v in zip(rows,probability):out[j,c['y'],c['x']]=fuse(c['score'],v,alpha)
        return out
    def scores(self,images):return torch.as_tensor(self.from_cache(self.cache(images),self.alpha))

def load_species(path):
    data=torch.load(path,map_location='cpu');base=RenderGroundingNet();base.load_state_dict(torch.load(data['base_checkpoint'],map_location='cpu')['state_dict']);verifier=SpeciesVerifier();verifier.load_state_dict(data['verifier_state_dict']);return SpeciesScorer(base,verifier,data['alpha']).eval(),data
