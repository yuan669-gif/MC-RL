"""Use training-world RGB pairs and development negatives, never test episodes."""
import csv
import json
import numpy as np
from hunt_probe import HERE, FOOD

REPLAY = FOOD/'runs/hunting_local_species_01'
TRAIN = (8610,8611,8612)
VALID = (8620,8621)
RETAIN = (7030,7031)
FIELD = (8520,8521,8522)


def examples(seed):
    with np.load(HERE/'flock'/f'world_{seed}.npz') as d:
        back = {i:im for i,t,im in zip(d['pose'],d['tick'],d['pov']) if t<0}
        assert len(back)==12
        for i,t,im,mask in zip(d['pose'],d['tick'],d['pov'],d['mask']):
            if t<0:
                yield 'empty',im,None,None
                continue
            # The moving shadow can dominate the difference mask. Require
            # visible wool or transient red tint on pixels which really changed.
            r,g,b = im.astype(np.int16).transpose(2,0,1)
            wool = (np.ptp(im,axis=2)<26)&(im.min(2)>84)
            tint = (r>115)&(r>g*1.35)&(r>b*1.25)&(g>40)&(abs(g-b)<35)
            body = mask.astype(bool) & (wool | (tint & (t<=12)))
            if body.sum()<5 or body.sum()<mask.sum()*.1:
                continue
            y,x = np.nonzero(body)
            if np.ptp(x)<2 or np.ptp(y)<1:
                continue
            group = 'near' if t==0 else 'early' if t<=12 else 'small' if body.sum()<40 else 'later'
            yield group,im,body,back[i]


def training_pools():
    from mc_rl.hunt_local_verifier import local_crop
    pools = {}
    with np.load(REPLAY/'training/patches.npz') as old:
        worlds = sorted(int(x.split('_')[-1]) for x in np.unique(old['world']))
        assert len(set(worlds+list(TRAIN+VALID+RETAIN+FIELD)))==len(worlds+list(TRAIN+VALID+RETAIN+FIELD))
        crops,labels = old['crop'],old['label']
        for k,name in enumerate(['background','cow','pig']):
            pools[name] = crops[labels==k]
    rng = np.random.default_rng(20261214)
    for seed in TRAIN:
        for group,im,body,bg in examples(seed):
            if group=='empty':
                continue
            y,x = np.nonzero(body)
            i = rng.integers(len(x))
            for cx,cy in [(x.mean(),y.mean()),(x[i],y[i])]:
                center = ((cx+.5)/64,(cy+.5)/64)
                pools.setdefault(group,[]).append(local_crop(im,center))
                pools.setdefault('paired',[]).append(local_crop(bg,center))
    # Review labels describe the false peak, not the entire frame.
    with (HERE/'review_frames.csv').open() as f:
        notes = list(csv.DictReader(f))
    for seed in FIELD:
        case = f'field_01/{seed}'
        rows = list(map(json.loads,(HERE/case/'trace.jsonl').read_text().splitlines()))
        with np.load(HERE/case/'frames.npz') as d:
            frames = d['frames']
            for r in notes:
                if r['case']!=case:
                    continue
                i = int(r['frame_index'])
                assert rows[i]['tick']==int(r['tick']) and r['split']=='development'
                pools.setdefault('field',[]).append(local_crop(frames[i],rows[i]['center']))
    assert len(pools['field'])==16
    return {k:np.asarray(v) for k,v in pools.items()},worlds


def validation(seed):
    if seed in VALID:
        for group,im,body,_ in examples(seed):
            yield group,im,body
    elif seed in RETAIN:
        root = REPLAY/'additional/validation'
        meta = json.loads((root/f'metadata_{seed}.json').read_text())
        with np.load(root/f'world_{seed}.npz') as d:
            assert len(meta)==len(d['pov'])
            for row,im,mask in zip(meta,d['pov'],d['mask']):
                yield row['kind'] if mask.any() else 'empty',im,mask.astype(bool) if mask.any() else None
    else:
        raise ValueError(seed)
