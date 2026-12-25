"""Frozen detector with a four-way RGB patch verifier, for isolated tests."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from hunt_probe import load_models
from flock_data import VALID, RETAIN, validation


def expand_verifier(visual):
    old = visual.verifier.kind
    assert old.out_features==3
    new = nn.Linear(old.in_features,4)
    with torch.no_grad():
        new.weight[:3].copy_(old.weight)
        new.bias[:3].copy_(old.bias)
        new.weight[3].copy_(old.weight[1:].mean(0))
        new.bias[3].copy_(old.bias[1:].mean()-2)
    visual.verifier.kind = new


def load_flock(path):
    visual,threshold,net,cfg = load_models()
    data = torch.load(path,map_location='cpu')
    assert data['threshold']==threshold and data['alpha']==visual.alpha
    expand_verifier(visual)
    visual.verifier.load_state_dict(data['verifier_state_dict'])
    return visual.eval(),threshold,net,cfg


def cache_validation(visual):
    from mc_rl.hunt_local_verifier import proposals,local_crop
    cache = []
    crops = []
    for seed in VALID+RETAIN:
        records = list(validation(seed))
        for start in range(0,len(records),32):
            batch = records[start:start+32]
            with torch.no_grad():
                heat = visual.base.scores(torch.as_tensor(np.stack([row[1] for row in batch]))).numpy()
            for (kind,im,mask),q in zip(batch,heat):
                hits,priors = [],[]
                for cand in proposals(q,limit=16,minimum=.005):
                    x,y = cand['x']*2+1,cand['y']*2+1
                    hits.append(mask is not None and bool(mask[max(0,y-2):y+3,max(0,x-2):x+3].any()))
                    priors.append(cand['score']**visual.alpha)
                    crops.append(local_crop(im,cand['center']))
                cache.append((str(seed),kind,hits,np.array(priors)))
    return torch.as_tensor(np.stack(crops)),cache


@torch.no_grad()
def measure(verifier,threshold,data):
    patches,rows = data
    verifier.eval()
    prob = torch.cat([verifier(batch).softmax(-1)[:,1:].sum(-1) for batch in patches.split(256)]).numpy()
    stats = defaultdict(lambda:dict(n=0,covered=0,localized=0,wrong=0,high_wrong=0))
    i = 0
    for world,kind,hits,prior in rows:
        scores = prob[i:i+len(hits)]*prior
        i += len(hits)
        j = scores.argmax() if len(hits) else None
        peak = scores[j] if len(hits) else 0
        correct = bool(len(hits) and hits[j])
        for key in [kind,world+'/'+kind]:
            bucket = stats[key]
            bucket['n'] += 1
            bucket['covered'] += int(any(hits))
            bucket['localized'] += int(correct and peak>=threshold)
            bucket['wrong'] += int(not correct and peak>=threshold)
            bucket['high_wrong'] += int(not correct and peak>=.7)
    assert i==len(prob)
    return dict(stats)


def ratio(stats,key,metric='localized'):
    return stats[key][metric]/stats[key]['n']


def display(stats):
    return ' '.join(f"{k}={v['localized']}/{v['n']}" if k!='empty' else
                    f"empty_FP={v['wrong']}/{v['n']}" for k,v in stats.items() if '/' not in k)
