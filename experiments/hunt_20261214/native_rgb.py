"""128x128 RGB-only proposal coordinates, patch sampling and offline evaluation."""
import numpy as np
import torch
from collect_native import ROOT128, FIT
from collect_resolution import SEEDS as REPLAY
from resolution_pairs import read_pairs
from compare_resolution import crop, overlaps, MODEL, LABELS
from split_rgb import load_split, infer


def records(seed):
    if seed in REPLAY:
        for meta,_,image,mask in read_pairs(seed):
            band = meta['band']
            if band=='empty':
                band = 'wall' if meta['index']<12 else 'open'
            yield meta['species'],image,mask,band
    else:
        with np.load(ROOT128/f'{seed}.npz') as data:
            for kind,image,mask,band in zip(data['species'],data['pov'],data['mask'],data['group']):
                assert image.shape==(128,128,3) and mask.shape==(128,128)
                assert bool(mask.any())==(kind!='empty')
                yield str(kind),image,mask,str(band)


def proposals(heat):
    assert heat.shape==(64,64)
    work = heat.copy()
    for _ in range(16):
        y,x = np.unravel_index(work.argmax(),work.shape)
        score = float(work[y,x])
        if score<.005:
            break
        yield int(2*x+1),int(2*y+1),score
        work[max(0,y-4):y+5,max(0,x-4):x+5] = -1


@torch.no_grad()
def prepare(visual,seeds):
    rows = [(s,i,*r) for s in seeds for i,r in enumerate(records(s))]
    patches,idx,raw,xy,hits = [],[],[],[],[]
    for start in range(0,len(rows),12):
        batch = rows[start:start+12]
        images = torch.from_numpy(np.stack([r[3] for r in batch]))
        heat = visual.base.scores(images).numpy()
        for j,(_,_,_,im,mask,_) in enumerate(batch):
            for x,y,p in proposals(heat[j]):
                idx.append(start+j)
                raw.append(p)
                xy.append((x,y))
                hits.append(overlaps(mask,x,y))
                patches.append(crop(im,x,y,1))
    return dict(data=rows,patches=torch.from_numpy(np.stack(patches)),index=np.array(idx),
                raw=np.array(raw),prior=np.array(raw)**visual.alpha,xy=np.array(xy),
                hit=np.array(hits),band=np.array([r[5] for r in rows]))


def predict(det,species,cache,alpha):
    return infer(det,species,dict(cache,prior=cache['raw']**alpha))


def groups(cache):
    band = cache['band']
    names = np.array([r[2] for r in cache['data']])
    result = {k:names==k for k in ('empty',)+LABELS}
    for k in ('wall','open','near','far','moving','red_phase'):
        result[k] = band==k
    for b in ('near','far'):
        for k in LABELS:
            result[b+'_'+k] = (names==k)&(band==b)
    return result


def summarize(pred,t,ids):
    ok = pred['score']>=t
    hit = pred['hit']
    typed = hit & (pred['kind']==pred['truth'])
    return {key:dict(n=int(m.sum()),localized=int((m&hit&ok).sum()),
                     typed=int((m&typed&ok).sum()),wrong=int((m&ok&~hit).sum()),
                     high_wrong=int((m&~hit&(pred['score']>=.7)).sum()))
            for key,m in ids.items()}


def training_pools(cache,det):
    assert set(r[0] for r in cache['data'])==set(FIT)
    patches = cache['patches']
    with torch.no_grad():
        det.eval()
        score = torch.cat([det(x).sigmoid() for x in patches.split(256)]).numpy()*cache['prior']
    pools = {}
    rng = np.random.default_rng(12815)
    by_frame = [[] for _ in cache['data']]
    for j,i in enumerate(cache['index']):
        by_frame[i].append(j)
    for i,(_,_,kind,im,mask,band) in enumerate(cache['data']):
        ids = sorted(by_frame[i],key=lambda j:-score[j])
        if kind=='empty':
            # At most four high-scoring false candidates per background view.
            for j in ids[:4]:
                pools.setdefault(band,[]).append(patches[j].numpy())
            for _ in range(2):
                x,y = rng.integers(6,122,2)
                pools.setdefault('random',[]).append(crop(im,x,y,1))
            continue
        key = band+'_'+kind if band in ('near','far') else band
        positive = pools.setdefault(key,[])
        v,u = np.nonzero(mask)
        center = np.argmin((u-u.mean())**2+(v-v.mean())**2)
        for k in [center,*rng.integers(len(u),size=2)]:
            positive.append(crop(im,int(u[k]),int(v[k]),1))
        # Include partial bodies at actual proposal locations, excluding
        # marginal hits where the local view could contain only background.
        for j in ids:
            x,y = cache['xy'][j]
            if mask[max(0,y-3):y+4,max(0,x-3):x+4].sum()>=4:
                positive.append(patches[j].numpy())
    return {k:np.stack(v) for k,v in pools.items()}


def batch(rng,pools):
    samples = [('wall',15,0),('open',12,0),('random',5,0),
               ('near_cow',5,1),('far_cow',6,1),('near_pig',5,2),('far_pig',6,2),
               ('near_sheep',6,3),('far_sheep',4,3),('moving',3,3),('red_phase',2,3)]
    x,y = [],[]
    for key,count,label in samples:
        p = pools[key]
        x.append(p[rng.integers(len(p),size=count)])
        y.extend([label]*count)
    x = np.concatenate(x).astype(np.float32)
    flip = rng.random(len(x))<.5
    x[flip] = x[flip,:,::-1]
    x *= rng.uniform(.85,1.15,(len(x),1,1,1))
    # The only species loss inputs are actual animal patches.
    return torch.from_numpy(x.clip(0,255).astype(np.uint8)),torch.tensor(y)


def load_native(path):
    state = torch.load(path,map_location='cpu')
    assert state['resolution']==128
    (visual,_,_,_),species = load_split(MODEL)
    visual.verifier.load_state_dict(state['detector'])
    species.load_state_dict(state['species'])
    visual.alpha = state['alpha']
    return visual.eval(),species.eval(),state['threshold']
