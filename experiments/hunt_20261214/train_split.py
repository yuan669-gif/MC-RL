"""Sequential training of two independent RGB classifiers in one CPU process."""
import argparse
import hashlib
import json
import numpy as np
import torch
from hunt_probe import HERE, guard
from flock_model import load_flock
from flock_data import VALID, RETAIN
from background_pools import PARENT, build, batch
from collect_background import CAL,FRESH
from species_calibration import evaluate, predict
from train_flock import select
from split_rgb import (PARENT02, MOVING_CAL, MOVING_EVAL, initialize, load_split,
                       cache_for, objectives, infer, choose_threshold)

RUN = HERE/'flock_train_03'
AUDIT = HERE/'split_check_03.json'
CAL_MAPS = CAL+(MOVING_CAL,)
EPOCHS = 16
SEED = 31214


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(rng,pools):
    x,y = batch(pools,rng)
    images = pools['early']
    extra = images[rng.integers(len(images),size=4)].copy()
    if rng.random()<.5:
        extra = extra[:,:,::-1].copy()
    return x,y,torch.from_numpy(extra)


def representative_crops(cache):
    # One fixed positive proposal per covered frame. Selection of the
    # species model is independent of the current detector and threshold.
    indices = {}
    for j,i in enumerate(cache['index']):
        if cache['hit'][j] and (i not in indices or cache['prior'][j]>cache['prior'][indices[i]]):
            indices[i] = j
    crops = cache['patches'][list(indices.values())].clone()
    return crops,np.array([cache['data'][i][2] for i in indices])


@torch.no_grad()
def class_score(species,refs):
    patches,groups = refs
    species.eval()
    preds = torch.cat([species(x) for x in patches.split(256)]).argmax(1).numpy()
    acc = {}
    for name in np.unique(groups):
        truth = {'cow':0,'pig':1}.get(name,2)
        acc[str(name)] = float((preds[groups==name]==truth).mean())
    sheep = np.mean([v for k,v in acc.items() if k not in ('cow','pig')])
    return float((acc['cow']+acc['pig']+sheep)/3),acc


def check(visual,species,cache,pools):
    parent,_,_,_ = load_flock(PARENT02)
    orig = predict(parent.verifier,cache)
    det = visual.verifier
    before = infer(det,species,cache)
    np.testing.assert_allclose(before['score'],orig['score'],atol=2e-6)
    np.testing.assert_array_equal(before['best'],orig['best'])
    x,y,extra = inputs(np.random.default_rng(SEED),pools)
    d,c = objectives(det,species,x,y,extra)
    assert torch.isfinite(d+c)
    assert all(g is None for g in torch.autograd.grad(d,tuple(species.parameters()),allow_unused=True))
    assert all(g is None for g in torch.autograd.grad(c,tuple(det.parameters()),allow_unused=True))
    # Force every classifier output to pig. Scores and selected locations
    # must be bit-for-bit identical, including after calibration.
    state = {k:v.detach().clone() for k,v in species.kind.state_dict().items()}
    with torch.no_grad():
        species.kind.weight.zero_()
        species.kind.bias.copy_(torch.tensor([-100.,100.,-100.]))
    changed = infer(det,species,cache)
    species.kind.load_state_dict(state)
    flips = int((changed['kind']!=before['kind']).sum())
    assert flips>0
    for key in ('best','score','hit'):
        np.testing.assert_array_equal(before[key],changed[key])
    t,score = choose_threshold(before,CAL_MAPS)
    assert (t,score)==choose_threshold(changed,CAL_MAPS)
    # Exercise the real scorer's binary probability interface too.
    images = np.stack([r[3] for r in cache['data'][:16]])
    with torch.no_grad():
        heat = visual.scores(torch.from_numpy(images)).numpy()
    np.testing.assert_allclose(heat.max((1,2)),before['score'][:len(images)],atol=2e-6)
    print('ISOLATED gradients, changed labels',flips,'identical peaks and scores',len(cache['data']))


def describe(stats):
    return ' '.join(f"{k}={stats[k]['localized']}/{stats[k]['n']}" for k in
                    ('cow','pig','sheep','early','small') if k in stats and stats[k]['n'])+(
                    f" empty_FP={stats['empty']['wrong']}/{stats['empty']['n']}")


def evaluate_final():
    (visual,t,_,_),species = load_split(RUN/'candidate.pt')
    parent,_,_,_ = load_flock(PARENT02)
    previous = json.loads((PARENT02.parent/'validation.json').read_text())
    result = dict(threshold=t,deployed=False)
    for field,seeds in [('validation',VALID+RETAIN),('fresh',FRESH),('moving',(MOVING_EVAL,))]:
        cache = cache_for(visual,seeds)
        prev = evaluate(predict(parent.verifier,cache),previous['thresholds'])
        if field!='moving':
            assert prev==previous[field]['per_species']
        pred = infer(visual.verifier,species,cache)
        stats = evaluate(pred,t)
        result[field] = dict(previous=prev,split=stats,fixed_017=evaluate(pred,.17))
        print(field,'previous',describe(prev),'split',describe(stats),flush=True)
    baseline = previous['validation']['original']
    val = result['validation']['split']
    result['localization_gate'] = select(val,baseline)[0]
    result['class_retention'] = all(val[k]['typed']>=baseline[k]['typed'] for k in ('cow','pig'))
    (RUN/'validation.json').write_text(json.dumps(result,indent=2))


def optimizer(module):
    return torch.optim.AdamW([dict(params=module.kind.parameters(),lr=2e-4),
                              dict(params=module.pool.parameters(),lr=6e-5),
                              dict(params=module.features.parameters(),lr=1.5e-5)],weight_decay=1e-4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    guard()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    miner,_,_,_ = load_flock(PARENT)
    # Reproduce the previous run's CPU reduction order for the mining audit.
    torch.set_num_threads(2)
    pools,info = build(miner,save_review=False)
    old = json.loads((PARENT02.parent/'config.json').read_text())
    info = json.loads(json.dumps(info))
    assert all(info[k]==old[k] for k in info)
    info['splits']['calibration'].append(MOVING_CAL)
    info['splits']['moving_test'] = [MOVING_EVAL]
    seeds = sum(info['splits'].values(),[])
    assert len(set(seeds))==len(seeds)
    info.update(parent02=digest(PARENT02),epochs=EPOCHS,seed=SEED,
                moving_hashes={str(s):digest(HERE/'flock'/f'world_{s}.npz') for s in (MOVING_CAL,MOVING_EVAL)})
    visual,species,_,_ = initialize()
    torch.set_num_threads(2)
    det = visual.verifier
    cache = cache_for(visual,CAL_MAPS)
    refs = representative_crops(cache)
    info['calibration_frames'] = len(cache['data'])
    print('CALIBRATION',CAL_MAPS,len(cache['data']),'frames. Replay hard negatives:',len(pools['mined']),flush=True)
    if args.check:
        check(visual,species,cache,pools)
        print('CLASS CHECK',class_score(species,refs))
        print('CALIBRATION CHECK',describe(evaluate(infer(det,species,cache),.17)))
        AUDIT.write_text(json.dumps(info,indent=2))
        print('CHECK_OK no updates')
        return
    assert info==json.loads(AUDIT.read_text())
    RUN.mkdir()
    (RUN/'config.json').write_text(json.dumps(info,indent=2))
    models = dict(detector=det,species=species)
    opts = {k:optimizer(m) for k,m in models.items()}
    best = {}
    saved = {}
    for epoch in range(1,EPOCHS+1):
        for model in models.values():
            model.train()
            for p in model.features.parameters():
                p.requires_grad_(epoch>=3)
        losses = []
        for step in range(1,121):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            d,c = objectives(det,species,*inputs(rng,pools))
            if not torch.isfinite(d+c):
                raise RuntimeError('nonfinite loss')
            for name,loss in [('detector',d),('species',c)]:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(models[name].parameters(),1.)
                opts[name].step()
            losses.append([d.item(),c.item()])
            if step in (1,60,120):
                ld,lc = np.mean(losses,axis=0)
                print(f'TRAIN epoch {epoch}/{EPOCHS} step {step}/120 detection={ld:.5f} species={lc:.5f}',flush=True)
        pred = infer(det,species,cache)
        t,ds = choose_threshold(pred,CAL_MAPS)
        cs,acc = class_score(species,refs)
        stats = evaluate(pred,t)
        row = dict(epoch=epoch,threshold=t,detection_score=ds,species_score=cs,
                   class_accuracy=acc,loss=np.mean(losses,axis=0).tolist(),calibration=stats)
        with (RUN/'history.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        for name,score in [('detector',ds),('species',cs)]:
            if name not in best or score>best[name]['score']:
                saved[name] = {k:v.detach().clone() for k,v in models[name].state_dict().items()}
                best[name] = dict(epoch=epoch,score=score)
                if name=='detector':
                    best[name]['threshold'] = t
        torch.save(dict(**saved,threshold=best['detector']['threshold'],alpha=visual.alpha,
                        selection=best,classes=['cow','pig','sheep']),RUN/'candidate.pt')
        (RUN/'selection.json').write_text(json.dumps(best,indent=2))
        print('CALIBRATION',epoch,'threshold',t,describe(stats),'species macro',round(cs,4),flush=True)
    print('Validating selected pair, keep window open.',flush=True)
    evaluate_final()
    print('COMPLETE offline only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
