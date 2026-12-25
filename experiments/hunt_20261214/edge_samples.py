"""Prepare RGB-only verifier negatives, plus a separate forward drop dataset."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
import collect_edges as edge
from native_rgb import crop,proposals,records
from hunt_guard import TargetCheck

BANDS = ('drop','level','flower','birch','stone','hill')
BASE = edge.OUT.parent
PARENT = BASE/'transfer_01/public_then_local/candidate.pt'


def scenes(seeds):
    ims,labels = [],[]
    for seed in seeds:
        with np.load(edge.OUT/f'{seed}.npz') as z:
            assert int(z['seed'])==seed
            band,poses,images = z['band'],z['poses'],z['pov']
            assert images.shape==(176,128,128,3) and images.dtype==np.uint8
            assert np.allclose(poses[:80:2,1:],poses[1:80:2,1:])
            assert list(band)==['drop','level']*40+list(BANDS[2:])*24
            assert np.allclose(poses,[p[1:] for p in edge.layout(seed)[1]])
            ims.append(images)
            labels.append(band)
    return np.concatenate(ims),np.concatenate(labels)


@torch.no_grad()
def candidates(visual,seeds):
    images,labels = scenes(seeds)
    crops,ids,priors = [],[],[]
    for offset in range(0,len(images),12):
        chunk = images[offset:offset+12]
        scores = visual.base.scores(torch.from_numpy(chunk)).numpy()
        for i,(im,heat) in enumerate(zip(chunk,scores)):
            for x,y,raw in proposals(heat):
                ids.append(offset+i)
                crops.append(crop(im,x,y,1))
                priors.append(raw**visual.alpha)
    return torch.from_numpy(np.stack(crops)),np.array(ids),np.array(priors),labels


@torch.no_grad()
def scores(det,cache):
    crops,ids,priors,labels = cache
    det.eval()
    pr = torch.cat([det(x).sigmoid() for x in crops.split(256)]).numpy()*priors
    highest = np.zeros(len(labels))
    np.maximum.at(highest,ids,pr)
    return pr,highest


def mine(visual):
    cache = candidates(visual,edge.FIT)
    crops,ids,_,labels = cache
    pr,_ = scores(visual.verifier,cache)
    # Keep a maximum of two strong proposals per frame, stratified by scene.
    pools = {}
    for key in BANDS:
        ii = []
        for i in np.flatnonzero(labels==key):
            idx = np.flatnonzero(ids==i)
            ii.extend(idx[np.argsort(-pr[idx])[:2]])
        assert ii
        pools[key] = crops[ii].numpy()
    return pools


def extra_batch(rng,pools):
    out = []
    for k in BANDS:
        p = pools[k]
        out.append(p[rng.integers(len(p),size=2)])
    x = np.concatenate(out).astype(np.float32)
    flip = rng.random(len(x))<.5
    x[flip] = x[flip,:,::-1]
    x *= rng.uniform(.85,1.15,(len(x),1,1,1))
    return torch.from_numpy(x.clip(0,255).astype(np.uint8))


def ground_data(seeds,animals):
    images,labels = scenes(seeds)
    # The local paired animal arena has a flat central path. Keep animals
    # as additional no-drop examples to measure unnecessary stops.
    frames = [im for seed in animals for kind,im,_,band in records(seed)
              if kind!='empty' and band in ('near','far')]
    x = torch.from_numpy(np.concatenate([images,np.stack(frames)]))
    return x,np.concatenate([labels,np.full(len(frames),'animal')])


def temporal_replay():
    out = {}
    for run in ('field_01','field_02'):
        for seed in (8520,8521,8522,9130,9131,9132):
            tracker = TargetCheck()
            counts = Counter()
            for line in (BASE/run/str(seed)/'trace.jsonl').read_text().splitlines():
                r = json.loads(line)
                stable,loop = tracker.update(r)
                if loop:
                    counts['oscillation_frames'] += 1
                if r['action']=='attempt':
                    counts['attempts'] += 1
                    counts['kept'] += int(stable)
                if r['action'] in ('align_body','approach') and r['motion'].get('forward'):
                    counts['approaches'] += 1
                    counts['delayed'] += int(not stable)
            out[f'{run}/{seed}'] = dict(counts)
    return out
