"""Sequential, matched-budget transfer ablation. No game or policy updates."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from train_native import (guard, ROOT128, FIT, CAL, TEST, REPLAY, LABELS, digest,
                          load_native, prepare, training_pools, batch, losses,
                          predict, groups, summarize, representative_crops,
                          class_score, choose, describe, optimizer, check_inference)
from native_rgb import proposals, crop

SOURCE = ROOT128 / 'train_01' / 'candidate.pt'
EXT = ROOT128 / 'external_mobs'
OUT = ROOT128 / 'transfer_01'
SEED = 121509
WARM, TUNE, STEPS = 3, 7, 80
ARMS = ('local_only','public_then_local')


@torch.no_grad()
def public_pools(visual):
    meta = json.loads((EXT/'manifest.json').read_text())
    assert meta['split'] == 'train' and all(n.startswith('train-') for n in meta['files'])
    pools = {k: [] for k in (*LABELS,'paired','hard')}
    with np.load(EXT/'pairs.npz') as z:
        images, clean, masks, names, bg = (z[k] for k in ('pov','clean','mask','species','background'))
    assert images.shape == clean.shape == (len(meta['pairs']),128,128,3)
    assert bg.shape == (len(meta['backgrounds']),128,128,3)
    assert masks.shape == images.shape[:3] and masks.dtype == bool
    assert images.dtype == clean.dtype == bg.dtype == np.uint8
    assert list(names) == [r['kind'] for r in meta['pairs']]
    assert np.all(masks.sum((1,2)) == [r['pixels'] for r in meta['pairs']])
    rng = np.random.default_rng(SEED)
    for im,plate,m,kind in zip(images,clean,masks,names):
        # Sample a thick interior point plus a random visible point. Use the
        # same locations on the empty twin so scenery cannot predict the class.
        depth = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        y,x = np.nonzero(m)
        for j in [np.argmax(depth[y,x]),rng.integers(len(y))]:
            pools[kind].append(crop(im,int(x[j]),int(y[j]),1))
            pools['paired'].append(crop(plate,int(x[j]),int(y[j]),1))
    # Score background proposals only with the untouched native baseline.
    for i in range(0,len(bg),12):
        chunk = bg[i:i+12]
        heat = visual.base.scores(torch.from_numpy(chunk)).numpy()
        items, ids, priors = [], [], []
        for j,(im,h) in enumerate(zip(chunk,heat)):
            for x,y,p in proposals(h):
                ids.append(j)
                items.append(crop(im,x,y,1))
                priors.append(p**visual.alpha)
        if items:
            prob = visual.verifier(torch.from_numpy(np.stack(items))).sigmoid().numpy()
            scores = prob*np.asarray(priors)
            for j in range(len(chunk)):
                ix = np.flatnonzero(np.asarray(ids)==j)
                for k in ix[np.argsort(-scores[ix])[:3]]:
                    pools['hard'].append(items[k])
    return {k:np.stack(v) for k,v in pools.items()}


def public_batch(rng,pools):
    images, labels = [], []
    for kind,count,label in [('paired',16,0),('hard',16,0),('cow',11,1),('pig',11,2),('sheep',15,3)]:
        p = pools[kind]
        images.append(p[rng.integers(len(p),size=count)])
        labels.extend([label]*count)
    x = np.concatenate(images).astype(np.float32)
    flip = rng.random(len(x)) < .5
    x[flip] = x[flip,:,::-1]
    x *= rng.uniform(.85,1.15,(len(x),1,1,1))
    return torch.from_numpy(x.clip(0,255).astype(np.uint8)),torch.tensor(labels)


def sources():
    prior = json.loads((SOURCE.parent/'config.json').read_text())
    for s,h in prior['source_hashes'].items():
        assert digest(ROOT128/f'{s}.npz') == h
    ids = FIT+CAL+TEST+REPLAY
    assert len(set(ids)) == len(ids)
    hashes = {str(p.relative_to(ROOT128)):digest(p) for p in
              (SOURCE,EXT/'pairs.npz',EXT/'manifest.json',SOURCE.parent/'config.json')}
    field = json.loads((ROOT128/'field_01/config.json').read_text())
    assert hashes['train_01/candidate.pt'] == field['files']['experiments/hunt_20261214/native_128/train_01/candidate.pt']
    return dict(hashes=hashes,code=digest(Path(__file__)),train=FIT,calibration=CAL,
                test=TEST,replay=REPLAY,seed=SEED,arms=ARMS,warm=WARM,tune=TUNE,steps=STEPS)


def setup():
    info = sources()
    visual,cls,cut = load_native(SOURCE)
    torch.set_num_threads(2)
    assert not any(p.requires_grad for p in visual.base.parameters())
    assert LABELS == ('cow','pig','sheep')
    print('Preparing frozen baseline proposals on local TRAIN worlds',FIT,flush=True)
    local = training_pools(prepare(visual,FIT),visual.verifier)
    print('Preparing paired public patches and background false positives',flush=True)
    public = public_pools(visual)
    cache = prepare(visual,CAL)
    refs = representative_crops(cache)
    info['patches'] = {k:{name:len(x) for name,x in pool.items()}
                       for k,pool in [('local',local),('public',public)]}
    info['baseline_calibration'] = summarize(predict(visual.verifier,cls,cache,visual.alpha),cut,groups(cache))
    print('PATCHES',info['patches'],flush=True)
    print('BASELINE CAL',describe(info['baseline_calibration']),flush=True)
    for fn,pool in [(batch,local),(public_batch,public)]:
        x,y = fn(np.random.default_rng(SEED),pool)
        assert x.shape == (69,24,24,6) and Counter(y.tolist()) == {0:32,1:11,2:11,3:15}
        d,c = losses(visual.verifier,cls,x,y)
        assert torch.isfinite(d+c)
    return json.loads(json.dumps(info)),local,public,cache,refs


def train(arm,local,public,cache,refs):
    dest = OUT/arm
    dest.mkdir()
    visual,cls,_ = load_native(SOURCE)
    torch.set_num_threads(2)
    models = dict(detector=visual.verifier,species=cls)
    saved,best = {},{}
    for phase,epochs in [('warm',WARM),('fine_tune',TUNE)]:
        use_public = phase=='warm' and arm=='public_then_local'
        # Reset RNG and Adam state at the phase boundary so both arms see
        # exactly the same local fine-tune batches, in the same order.
        seed = SEED + int(phase=='fine_tune')
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        opts = {k:optimizer(m) for k,m in models.items()}
        for opt in opts.values():
            for group in opt.param_groups:
                group['lr'] *= .5
        for epoch in range(1,epochs+1):
            for model in models.values():
                model.train()
                for p in model.features.parameters():
                    p.requires_grad_(epoch>=2)
            history = []
            for step in range(1,STEPS+1):
                for opt in opts.values():
                    opt.zero_grad(set_to_none=True)
                x,y = public_batch(rng,public) if use_public else batch(rng,local)
                d,c = losses(visual.verifier,cls,x,y)
                if not torch.isfinite(d+c):
                    raise RuntimeError('non-finite loss')
                for k,loss in [('detector',d),('species',c)]:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(models[k].parameters(),1.,error_if_nonfinite=True)
                    opts[k].step()
                history.append([d.item(),c.item()])
                if step in (1,40,STEPS):
                    ld,lc = np.mean(history,axis=0)
                    print(f'TRAIN {arm} {phase} epoch={epoch}/{epochs} step={step}/{STEPS} det={ld:.5f} cls={lc:.5f}',flush=True)
            ds,t,a,stats = choose(visual.verifier,cls,cache)
            cs,acc = class_score(cls,refs)
            entry = dict(phase=phase,epoch=epoch,source='public' if use_public else 'local',
                         detection_score=ds,species_score=cs,threshold=t,alpha=a,
                         class_accuracy=acc,calibration=stats,loss=np.mean(history,axis=0).tolist())
            with (dest/'history.jsonl').open('a') as f:
                f.write(json.dumps(entry)+'\n')
            print('CAL',arm,phase,epoch,t,a,describe(stats),flush=True)
            if phase=='warm':
                continue
            for name,value in [('detector',ds),('species',cs)]:
                if name not in best or value>best[name]['score']:
                    saved[name] = {k:v.detach().clone() for k,v in models[name].state_dict().items()}
                    best[name] = dict(epoch=epoch,score=value)
                    if name=='detector':
                        best[name].update(threshold=t,alpha=a)
            torch.save(dict(**saved,resolution=128,classes=LABELS,selection=best,
                            threshold=best['detector']['threshold'],alpha=best['detector']['alpha']),
                       dest/'candidate.pt')
            (dest/'selection.json').write_text(json.dumps(best,indent=2))


def validate():
    runs = {'baseline':load_native(SOURCE)}
    for arm in ARMS:
        runs[arm] = load_native(OUT/arm/'candidate.pt')
    torch.set_num_threads(2)
    base,_,cut = runs['baseline']
    reference = json.loads((SOURCE.parent/'validation.json').read_text())
    summary,rows = {},[]
    for seed in TEST+REPLAY:
        cache = prepare(base,(seed,))
        ids = groups(cache)
        summary[seed] = {}
        for name,(model,cls,t) in runs.items():
            check_inference(model,cls,t,cache)
            for mode,alpha,threshold in [('selected',model.alpha,t),('fixed',base.alpha,cut)]:
                pred = predict(model.verifier,cls,cache,alpha)
                stats = summarize(pred,threshold,ids)
                if name=='baseline':
                    assert stats == reference['results'][str(seed)]['selected']
                summary[seed][name+'_'+mode] = stats
                print('VALIDATE',seed,name,mode,describe(stats),flush=True)
                for i,(_,idx,kind,_,_,group) in enumerate(cache['data']):
                    j = pred['best'][i]
                    x,y = cache['xy'][j] if j>=0 else (-1,-1)
                    rows.append(dict(seed=seed,frame=idx,truth=kind,group=group,model=name,mode=mode,
                                     threshold=threshold,alpha=alpha,score=float(pred['score'][i]),
                                     accepted=bool(pred['score'][i]>=threshold),x=x,y=y,
                                     kind=LABELS[pred['kind'][i]-1] if j>=0 else 'none',hit=bool(pred['hit'][i])))
    with (OUT/'frames.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (OUT/'validation.json').write_text(json.dumps(summary,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    guard()
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    info,local,public,cache,refs = setup()
    check = EXT/'preflight.json'
    if args.check:
        visual,cls,t = load_native(SOURCE)
        check_inference(visual,cls,t,cache)
        check.write_text(json.dumps(info,indent=2))
        print('CHECK_OK weights unchanged',flush=True)
        return
    assert info == json.loads(check.read_text()), 'preflight mismatch'
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(info,indent=2))
    for arm in ARMS:
        guard()
        train(arm,local,public,cache,refs)
    print('Both arms complete. Offline validation on held-out maps.',flush=True)
    guard()
    validate()
    assert sources()['hashes'] == info['hashes']
    print('COMPLETE offline only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
