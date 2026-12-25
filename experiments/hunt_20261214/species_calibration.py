"""Score frozen RGB proposals and calibrate species gates on separate maps."""
from itertools import product
import numpy as np
import torch
from collect_background import FIT, CAL, FRESH, OUT
from flock_data import VALID, RETAIN, validation

NAMES = ('empty','cow','pig','sheep')
GRID = (.10,.14,.17,.22,.28,.35,.45,.55,.65)


def records(seed):
    if seed in VALID+RETAIN:
        yield from validation(seed)
    else:
        assert seed in FIT+CAL+FRESH
        with np.load(OUT/f'world_{seed}.npz') as d:
            for kind,im,mask in zip(d['kind'],d['pov'],d['mask']):
                assert (kind=='empty') == (not mask.any())
                yield str(kind),im,mask.astype(bool) if mask.any() else None


@torch.inference_mode()
def prepare(visual,seeds,record_source=records):
    from mc_rl.hunt_local_verifier import proposals,local_crop
    data = [(seed,i,*r) for seed in seeds for i,r in enumerate(record_source(seed))]
    crops,indices,centers,priors,hits = [],[],[],[],[]
    for start in range(0,len(data),32):
        batch = data[start:start+32]
        heat = visual.base.scores(torch.as_tensor(np.stack([r[3] for r in batch]))).numpy()
        for offset,(_,_,_,im,mask) in enumerate(batch):
            for c in proposals(heat[offset],limit=16,minimum=.005):
                x,y = c['x']*2+1,c['y']*2+1
                crops.append(local_crop(im,c['center']))
                indices.append(start+offset)
                centers.append((x,y))
                priors.append(c['score']**visual.alpha)
                hits.append(mask is not None and bool(mask[max(0,y-2):y+3,max(0,x-2):x+3].any()))
    return dict(data=data,patches=torch.from_numpy(np.stack(crops)),index=np.asarray(indices),
                xy=np.asarray(centers),prior=np.asarray(priors),hit=np.asarray(hits))


@torch.inference_mode()
def predict(net,cache):
    # Same peak and animal score as the live detector. A class gate only
    # accepts or vetoes this peak and never manufactures a second target.
    net.eval()
    prob = torch.cat([net(x).softmax(-1) for x in cache['patches'].split(256)]).numpy()
    scores = prob[:,1:].sum(1)*cache['prior']
    classes = prob.argmax(1)
    n = len(cache['data'])
    best = np.full(n,-1,dtype=int)
    for j,i in enumerate(cache['index']):
        if best[i]<0 or scores[j]>scores[best[i]]:
            best[i] = j
    present = best>=0
    info = [r[:3] for r in cache['data']]
    return dict(score=np.where(present,scores[best],0.),kind=np.where(present,classes[best],0),
                hit=present & cache['hit'][best],best=best,
                truth=np.array([NAMES.index(k) if k in NAMES else 3 for _,_,k in info]),
                group=np.array([k for _,_,k in info]),seed=np.array([w for w,_,_ in info]))


def accepted(score,kind,thresholds):
    # Scalar control retains the previous sum-of-animal-probabilities rule.
    if np.isscalar(thresholds):
        return score>=thresholds
    limits = np.array([np.inf]+[thresholds[k] for k in NAMES[1:]])
    return score>=limits[kind]


def evaluate(pred,thresholds):
    ok = accepted(pred['score'],pred['kind'],thresholds)
    hit = pred['hit']
    typed = hit & (pred['kind']==pred['truth'])
    result = {}
    def count(key,ids):
        result[key] = dict(n=int(ids.sum()),localized=int((ids&ok&hit).sum()),
                           typed=int((ids&ok&typed).sum()),wrong=int((ids&ok&~hit).sum()),
                           high_wrong=int((ids&ok&~hit&(pred['score']>=.7)).sum()))
    for w in [None]+list(np.unique(pred['seed'])):
        use = np.ones(len(ok),bool) if w is None else pred['seed']==w
        prefix = '' if w is None else f'{w}/'
        for k in np.unique(pred['group'][use]):
            count(prefix+k,use&(pred['group']==k))
        count(prefix+'sheep',use&(pred['truth']==3))
    return result


def calibrate(pred):
    # Grid search only on calibration worlds. Balance localization and
    # species correctness, penalizing false peaks on empty frames.
    assert set(pred['seed'])==set(CAL)
    truth,kind,hit = pred['truth'],pred['kind'],pred['hit']
    choices = np.array(list(product(GRID,repeat=3)))
    penalty = np.zeros(len(choices))
    reward = np.zeros(len(choices))
    for w in CAL:
        scope = pred['seed']==w
        empty = scope & (truth==0)
        assert empty.sum()==90
        flags = (kind>0) & (pred['score']>=choices[:,np.maximum(0,kind-1)])
        errors = flags[:,empty].mean(1)
        penalty += errors*2
        for label in (1,2,3):
            ids = scope & (truth==label)
            assert ids.sum()>0
            reward += ((flags[:,ids]&hit[ids]).mean(1)+
                       (flags[:,ids]&hit[ids]&(kind[ids]==label)).mean(1))/6
    objective = (reward-penalty)/len(CAL)
    distance = abs(choices-.17).sum(1)
    # Resolve ties towards the original threshold.
    winner = np.lexsort((distance,-objective))[0]
    return dict(zip(NAMES[1:],choices[winner].tolist())),float(objective[winner])
