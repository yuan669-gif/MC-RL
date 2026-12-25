"""Offline resolution ablation; fixed RGB weights, cutoff, candidates and labels."""
import csv
import hashlib
import json
import time
import cv2
import numpy as np
import torch
from hunt_probe import HERE,guard
from split_rgb import load_split
from resolution_pairs import read_pairs, sheet, OUT, SEEDS

MODEL = HERE/'flock_train_03/candidate.pt'
MODES = ('native64','native128','down64','hybrid','scaled128','up128','cascade')
LABELS = ('cow','pig','sheep')


def crop(image,x,y,scale):
    views = []
    for r in (4*scale,10*scale):
        h,w = image.shape[:2]
        patch = image[max(0,y-r):y+r,max(0,x-r):x+r]
        patch = cv2.copyMakeBorder(patch,max(0,r-y),max(0,y+r-h),max(0,r-x),
                                   max(0,x+r-w),cv2.BORDER_REPLICATE)
        views.append(cv2.resize(patch,(24,24),interpolation=cv2.INTER_LINEAR))
    return np.concatenate(views,axis=2)


@torch.inference_mode()
def score(visual,species,im,mode,threshold):
    if mode=='up128':
        im = cv2.resize(im,(128,128),interpolation=cv2.INTER_LINEAR)
    if mode=='cascade':
        # Use only the 128 RGB observation. Keep a low-resolution positive,
        # otherwise try the native image. No distance labels at inference.
        low = score(visual,species,im,'down64',threshold)
        if low[2]>=threshold:
            return low
        high = score(visual,species,im,'native128',threshold)
        return (*high[:4],low[4]+high[4])
    coarse = cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) if mode in ('down64','hybrid') else im
    detail = im if mode=='hybrid' else coarse
    heat = visual.base.scores(torch.from_numpy(coarse[None]))[0].numpy().copy()
    h,w = heat.shape
    assert h==w==len(coarse)//2
    # Use the same angular suppression window and proposal budget. All
    # output coordinates refer to the common 128-pixel reference plane.
    radius = 2*(w//32)
    positions,priors,patches = [],[],[]
    for _ in range(16):
        y,x = np.unravel_index(heat.argmax(),heat.shape)
        p = float(heat[y,x])
        if p<.005:
            break
        u,v = (x+.5)/w,(y+.5)/h
        positions.append((int(u*128),int(v*128)))
        priors.append(p**visual.alpha)
        patches.append(crop(detail,round(u*len(detail)),round(v*len(detail)),
                            2 if mode=='scaled128' else 1))
        heat[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1] = -1
    if not patches:
        return -1,-1,0.,'none',positions
    crops = torch.from_numpy(np.stack(patches))
    values = visual.verifier(crops).sigmoid().numpy()*priors
    j = int(values.argmax())
    kind = LABELS[int(species(crops[j:j+1]).argmax(1).item())]
    return *positions[j],float(values[j]),kind,positions


def overlaps(mask,x,y):
    # Same 5x5 reference-cell footprint as the 64px validation.
    return x>=0 and bool(mask[max(0,y-4):y+6,max(0,x-4):x+6].any())


def stats(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in
               ('covered','accepted','localized','typed','wrong','high_wrong')},
               median_ms=round(float(np.median([r['ms'] for r in rows])),3))


def main():
    guard()
    cv2.setNumThreads(1)
    (visual,threshold,_,_),species = load_split(MODEL)
    assert threshold==.31
    pairs,seconds = [],{}
    for seed in SEEDS:
        rows = read_pairs(seed)
        sheet(seed,rows)
        for n in [64,128]:
            with np.load(OUT/f'{seed}_{n}.npz') as d:
                seconds[f'{seed}_{n}'] = float(d['seconds'])
        pairs.extend(rows)
    print('PAIR CHECK',[(m['seed'],m['index'],m['area64'],m['area128'],round(m['offset'],2))
          for m,_,_,_ in pairs if m['species']!='empty' and (m['area128']<8 or not 0<=m['offset']<2)])
    # Compare the native-64 implementation with the project's unmodified scorer.
    with torch.inference_mode():
        for m,a,b,mask in pairs:
            x,y,s,_,_ = score(visual,species,a,'native64',threshold)
            ref = visual.scores(torch.from_numpy(a[None]))[0].numpy()
            assert abs(float(ref.max())-s)<2e-6
            if s>0:
                assert abs(float(ref[y//4,x//4])-s)<2e-6
    print('BASELINE MATCH',len(pairs),flush=True)
    rows = []
    for m,a,b,mask in pairs:
        if m['species']!='empty' and m['area128']<8:
            continue
        for mode in MODES:
            im = a if mode in ('native64','up128') else b
            x,y,s,kind,positions = score(visual,species,im,mode,threshold)
            ok = bool(s>=threshold)
            hit = overlaps(mask,x,y)
            rows.append(dict(**m,mode=mode,x=x,y=y,score=s,prediction=kind,
                             proposals=len(positions),covered=any(overlaps(mask,u,v) for u,v in positions),
                             accepted=ok,localized=ok and hit,typed=ok and hit and kind==m['species'],
                             wrong=ok and not hit,high_wrong=s>=.7 and not hit))
    # Single-frame CPU latency after warm-up. Rotate order across frames.
    lookup = {(m['seed'],m['band']=='empty',m['index']):(a,b) for m,a,b,_ in pairs}
    timings = [[] for _ in rows]
    order = np.random.default_rng(8910)
    for _ in range(3):
        for i in order.permutation(len(rows)):
            r = rows[i]
            a,b = lookup[r['seed'],r['band']=='empty',r['index']]
            im = a if r['mode'] in ('native64','up128') else b
            start = time.perf_counter()
            score(visual,species,im,r['mode'],threshold)
            timings[i].append((time.perf_counter()-start)*1000)
    for r,times in zip(rows,timings):
        r['ms'] = round(float(np.median(times)),4)
    with (OUT/'predictions.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    report = dict(model=hashlib.sha256(MODEL.read_bytes()).hexdigest(),threshold=threshold,
                  render_seconds=seconds,threads=torch.get_num_threads(),modes={})
    for mode in MODES:
        block = [r for r in rows if r['mode']==mode]
        summary = dict(all=stats(block))
        for band in ('near','far','empty'):
            chosen = [r for r in block if r['band']==band]
            summary[band] = stats(chosen)
            for seed in SEEDS:
                summary[f'{seed}/{band}'] = stats([r for r in chosen if r['seed']==seed])
            if band!='empty':
                for label in LABELS:
                    summary[f'{band}/{label}'] = stats([r for r in chosen if r['species']==label])
        report['modes'][mode] = summary
        print(mode,'far',summary['far']['localized'],summary['far']['typed'],
              'near',summary['near']['typed'],'empty',summary['empty']['wrong'],
              'ms',summary['all']['median_ms'],flush=True)
    (OUT/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
