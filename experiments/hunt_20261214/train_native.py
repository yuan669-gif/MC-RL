"""Native 128x128 RGB fine-tuning. Frozen proposals, two independent heads."""
import argparse
import csv
import json
from collections import Counter
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from hunt_probe import guard
from collect_native import ROOT128,FIT,CAL,TEST
from native_rgb import (REPLAY,MODEL,LABELS,load_split,load_native,prepare,groups,
                        training_pools,batch,predict,summarize)
from train_split import digest,representative_crops,class_score,optimizer
from compare_resolution import score

RUN = ROOT128/'train_01'
CHECK = ROOT128/'preflight.json'
EPOCHS,STEPS = 16,100
RNG_SEED = 20261215


def describe(stats):
    keys = ['near_sheep','far','moving','wall','open']
    return ' '.join(f"{key}={stats[key]['wrong' if key in ('wall','open') else 'typed']}/{stats[key]['n']}"
                    for key in keys if stats[key]['n'])


def losses(det,species,x,y):
    good = y>0
    detection = F.binary_cross_entropy_with_logits(det(x),good.float())
    classification = F.cross_entropy(species(x[good]),y[good]-1)
    return detection,classification


def choose(det,species,cache):
    # Calibrate on the dedicated world only. Class predictions do not affect
    # foreground selection, even when an animal is red or hard to classify.
    assert {r[0] for r in cache['data']}==set(CAL)
    ids = groups(cache)
    keys = ['near_cow','near_pig','near_sheep','far_cow','far_pig','far_sheep','red_phase','moving']
    best = None
    for alpha in (.5,.30,.18):
        pred = predict(det,species,cache,alpha)
        for threshold in (.15,.20,.25,.28,.31,.35,.4,.45,.5,.55,.60,.65,.70):
            stats = summarize(pred,threshold,ids)
            recall = np.mean([stats[k]['localized']/stats[k]['n'] for k in keys])
            fp = stats['empty']['wrong']/stats['empty']['n']
            wall = stats['wall']['wrong']/stats['wall']['n']
            wrong = sum(stats[k]['wrong'] for k in keys)/sum(stats[k]['n'] for k in keys)
            value = float(recall-.5*wrong-1.5*fp-.5*wall)
            rank = value,-abs(threshold-.31),-abs(alpha-.5)
            if best is None or rank>best[0]:
                best = rank,threshold,alpha,stats
    rank,t,a,stats = best
    return rank[0],t,a,stats


def check_inference(visual,species,t,cache):
    pred = predict(visual.verifier,species,cache,visual.alpha)
    for i in np.linspace(0,len(cache['data'])-1,25,dtype=int):
        image = cache['data'][i][3]
        x,y,s,k,_ = score(visual,species,image,'native128',t)
        assert abs(s-pred['score'][i])<1e-4
        if s>=t:
            assert tuple(cache['xy'][pred['best'][i]])==(x,y)
            assert LABELS[pred['kind'][i]-1]==k


def check_replay(previous):
    old_report = json.loads((ROOT128.parent/'resolution_01/results.json').read_text())
    assert digest(MODEL)==old_report['model']
    for k in ('near','far','empty'):
        for field in ('n','localized','typed','wrong'):
            actual = sum(previous[s][k][field] for s in REPLAY)
            assert actual==old_report['modes']['native128'][k][field],(k,field,actual)


def validate():
    new,head,t = load_native(RUN/'candidate.pt')
    (old,t0,_,_),parent = load_split(MODEL)
    summary = dict(resolution=128,threshold=t,alpha=new.alpha,deployed=False,results={})
    rows = []
    for seed in TEST+REPLAY:
        cache = prepare(new,(seed,))
        ids = groups(cache)
        reference = predict(old.verifier,parent,cache,old.alpha)
        trained = predict(new.verifier,head,cache,new.alpha)
        fixed = predict(new.verifier,head,cache,old.alpha)
        values = dict(original=summarize(reference,t0,ids),fixed=summarize(fixed,t0,ids),
                      selected=summarize(trained,t,ids))
        summary['results'][seed] = values
        for name in ['original','selected']:
            print('VALIDATE',seed,name,describe(values[name]),flush=True)
        for i,(_,frame,kind,_,_,band) in enumerate(cache['data']):
            row = dict(seed=seed,index=frame,truth=kind,group=band)
            for label,p,cutoff in [('original',reference,t0),('selected',trained,t)]:
                j = p['best'][i]
                row[label+'_score'] = float(p['score'][i])
                row[label+'_kind'] = LABELS[p['kind'][i]-1] if j>=0 else 'none'
                row[label+'_pass'] = bool(p['score'][i]>=cutoff)
                row[label+'_hit'] = bool(p['hit'][i])
            rows.append(row)
    check_replay({s:summary['results'][s]['original'] for s in REPLAY})
    with (RUN/'frames.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (RUN/'validation.json').write_text(json.dumps(summary,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    guard()
    rng = np.random.default_rng(RNG_SEED)
    torch.manual_seed(RNG_SEED)
    cv2.setNumThreads(1)
    (visual,t0,_,_),species = load_split(MODEL)
    torch.set_num_threads(2)
    det = visual.verifier
    splits = dict(training=FIT,calibration=CAL,test=TEST,prior_comparison=REPLAY)
    all_ids = FIT+CAL+TEST+REPLAY
    assert len(all_ids)==len(set(all_ids))
    assert not any(p.requires_grad for p in visual.base.parameters())
    print('Preparing native 128x128 patches, frozen proposal network',flush=True)
    fit = prepare(visual,FIT)
    pools = training_pools(fit,det)
    counts = {s:dict(Counter(r[5] for r in fit['data'] if r[0]==s)) for s in FIT}
    del fit
    cache = prepare(visual,CAL)
    refs = representative_crops(cache)
    baseline = summarize(predict(det,species,cache,visual.alpha),t0,groups(cache))
    info = dict(splits=splits,source=digest(MODEL),resolution=128,epochs=EPOCHS,steps=STEPS,
                seed=RNG_SEED,training_counts=counts,patches={k:len(v) for k,v in pools.items()},
                source_hashes={s:digest(ROOT128/f'{s}.npz') for s in FIT+CAL+TEST},
                calibration_baseline=baseline)
    info = json.loads(json.dumps(info))
    print('FIT FRAMES',counts,flush=True)
    print('PATCHES',info['patches'],flush=True)
    print('BASELINE',describe(baseline),flush=True)
    if args.check:
        check_inference(visual,species,t0,cache)
        previous = {}
        for s in REPLAY:
            replay = prepare(visual,(s,))
            previous[s] = summarize(predict(det,species,replay,visual.alpha),t0,groups(replay))
        check_replay(previous)
        print('Verified previous native128 results on both reference worlds')
        d,c = losses(det,species,*batch(rng,pools))
        assert torch.isfinite(d+c)
        assert all(g is None for g in torch.autograd.grad(d,tuple(species.parameters()),allow_unused=True))
        assert all(g is None for g in torch.autograd.grad(c,tuple(det.parameters()),allow_unused=True))
        print('CHECK calibration',choose(det,species,cache)[:3],class_score(species,refs))
        CHECK.write_text(json.dumps(info,indent=2))
        print('CHECK_OK unchanged weights')
        return
    assert info==json.loads(CHECK.read_text()),'Native inputs changed since check'
    RUN.mkdir()
    (RUN/'config.json').write_text(json.dumps(info,indent=2))
    models = dict(detector=det,species=species)
    opts = {name:optimizer(module) for name,module in models.items()}
    best,saved = {},{}
    for epoch in range(1,EPOCHS+1):
        for model in models.values():
            model.train()
            for p in model.features.parameters():
                p.requires_grad_(epoch>=3)
        history = []
        for step in range(1,STEPS+1):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            d,c = losses(det,species,*batch(rng,pools))
            if not torch.isfinite(d+c):
                raise RuntimeError('non-finite loss')
            for name,loss in [('detector',d),('species',c)]:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(models[name].parameters(),1.)
                opts[name].step()
            history.append((d.item(),c.item()))
            if step in (1,50,STEPS):
                ld,lc = np.mean(history,axis=0)
                print(f'TRAIN epoch {epoch}/{EPOCHS} step {step}/{STEPS} detection={ld:.5f} species={lc:.5f}',flush=True)
        ds,t,a,stats = choose(det,species,cache)
        cs,acc = class_score(species,refs)
        entry = dict(epoch=epoch,detection_score=ds,species_score=cs,threshold=t,alpha=a,
                     class_accuracy=acc,calibration=stats,loss=np.mean(history,axis=0).tolist())
        with (RUN/'history.jsonl').open('a') as f:
            f.write(json.dumps(entry)+'\n')
        for name,value in [('detector',ds),('species',cs)]:
            if name not in best or value>best[name]['score']:
                saved[name] = {k:v.detach().clone() for k,v in models[name].state_dict().items()}
                best[name] = dict(epoch=epoch,score=value)
                if name=='detector':
                    best[name].update(threshold=t,alpha=a)
        torch.save(dict(**saved,resolution=128,classes=LABELS,selection=best,
                        threshold=best['detector']['threshold'],alpha=best['detector']['alpha']),
                   RUN/'candidate.pt')
        (RUN/'selection.json').write_text(json.dumps(best,indent=2))
        print('CALIBRATION',epoch,t,a,describe(stats),flush=True)
    print('Validating selected pair on separate maps. Keep window open.',flush=True)
    validate()
    print('COMPLETE offline only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
