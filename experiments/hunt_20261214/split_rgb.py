"""Animal localization independent of species prediction. RGB-only input."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hunt_probe import HERE
from flock_model import load_flock
from flock_data import examples
from species_calibration import NAMES, records, prepare, evaluate

PARENT02 = HERE/'flock_train_02/candidate.pt'
MOVING_CAL = 8820
MOVING_EVAL = 8830


class AnimalOdds(nn.Module):
    def forward(self,x):
        # Binary log-odds of foreground at initialization. These channels
        # receive only the binary loss, never species targets.
        return torch.logsumexp(x[:,1:],dim=1)-x[:,0]


def initialize():
    visual,_,net,cfg = load_flock(PARENT02)
    detector = visual.verifier
    species = deepcopy(detector)
    output = nn.Linear(species.kind.in_features,3)
    with torch.no_grad():
        output.weight.copy_(species.kind.weight[1:])
        output.bias.copy_(species.kind.bias[1:])
    species.kind = output
    detector.kind = nn.Sequential(detector.kind,AnimalOdds())
    assert not ({p.data_ptr() for p in detector.parameters()} &
                {p.data_ptr() for p in species.parameters()})
    return visual.eval(),species.eval(),net,cfg


def load_split(path):
    state = torch.load(path,map_location='cpu')
    visual,species,net,cfg = initialize()
    assert state['alpha']==visual.alpha
    visual.verifier.load_state_dict(state['detector'])
    species.load_state_dict(state['species'])
    # The tracking interface calls visual.scores, which uses only detector.
    return (visual.eval(),state['threshold'],net,cfg),species.eval()


def source(seed):
    if seed in (MOVING_CAL,MOVING_EVAL):
        for kind,im,mask,_ in examples(seed):
            yield kind,im,mask
    else:
        yield from records(seed)


def cache_for(visual,seeds):
    return prepare(visual,seeds,record_source=source)


def objectives(detector,species,x,y,extra):
    det = F.binary_cross_entropy_with_logits(detector(x),(y>0).float())
    pos = y>0
    # Extra early sheep examples for the classifier only.
    images = torch.cat((x[pos],extra))
    labels = torch.cat((y[pos]-1,y.new_full((len(extra),),2)))
    cls = F.cross_entropy(species(images),labels)
    return det,cls


@torch.inference_mode()
def infer(detector,species,cache):
    detector.eval()
    species.eval()
    patches = cache['patches']
    prob = torch.cat([detector(x).sigmoid() for x in patches.split(256)]).numpy()
    scores = prob*cache['prior']
    n = len(cache['data'])
    best = np.full(n,-1,dtype=int)
    for j,i in enumerate(cache['index']):
        if best[i]<0 or scores[j]>scores[best[i]]:
            best[i] = j
    present = best>=0
    # Species is queried only after selecting the target.
    kind = np.zeros(n,dtype=int)
    if present.any():
        winners = patches[best[present]]
        kind[present] = 1+torch.cat([species(x) for x in winners.split(256)]).argmax(1).numpy()
    info = [r[:3] for r in cache['data']]
    return dict(score=np.where(present,scores[best],0.),kind=kind,
                hit=present & cache['hit'][best],best=best,
                truth=np.array([NAMES.index(k) if k in NAMES else 3 for _,_,k in info]),
                group=np.array([k for _,_,k in info]),seed=np.array([w for w,_,_ in info]))


def choose_threshold(pred,cal):
    # A single cutoff for the binary detector, chosen without species logits.
    assert set(pred['seed'])==set(cal) and MOVING_EVAL not in cal
    keys = ['cow','pig','near','early','small','later']
    candidates = []
    for t in (.17,.14,.20,.23,.26,.28,.31,.35,.40,.45,.5,.55,.60,.65):
        stats = evaluate(pred,t)
        recall = np.mean([stats[k]['localized']/stats[k]['n'] for k in keys])
        false = stats['empty']['wrong']/stats['empty']['n']
        missed_peak = sum(stats[k]['wrong'] for k in keys)/sum(stats[k]['n'] for k in keys)
        candidates.append((float(recall-2*false-.25*missed_peak),-abs(t-.17),t))
    score,_,t = max(candidates)
    return t,score
