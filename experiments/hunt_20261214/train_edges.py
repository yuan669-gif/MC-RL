"""Serial hard-negative verifier fine-tune and separate RGB ledge classifier."""
import argparse
import json
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from hunt_probe import HERE,guard
from train_native import (FIT,CAL,TEST,REPLAY,LABELS,prepare,training_pools,batch,
    digest,optimizer,load_native,groups,summarize,predict,check_inference)
from edge_samples import (edge,BASE,PARENT,BANDS,mine,extra_batch,candidates,
                          scores,ground_data,temporal_replay)
from hunt_guard import GroundNet

RUN = BASE/'hard_01'
CHECK = edge.OUT/'preflight.json'
SEED = 121621
DET_EPOCHS,STEPS,GROUND_EPOCHS = 10,80,20


def report(msg,**entry):
    print(msg,entry,flush=True)
    with (RUN/'history.jsonl').open('a') as f:
        f.write(json.dumps(dict(stage=msg,**entry))+'\n')


def config():
    seeds = FIT+CAL+TEST+edge.FIT+edge.CAL+edge.TEST+REPLAY
    assert len(seeds)==len(set(seeds))
    assert digest(PARENT)=='dae50fde43d60e82df3d38b1ff591cbb4edda6cee87a0fe18da9fb535e2a5b97'
    files = [PARENT]+[BASE/f'{s}.npz' for s in FIT+CAL+TEST]
    files += [edge.OUT/f'{s}.npz' for s in edge.FIT+edge.CAL+edge.TEST]
    files += [HERE/k for k in ('train_edges.py','hunt_guard.py','edge_samples.py','collect_edges.py')]
    return dict(files={str(p.relative_to(HERE)):digest(p) for p in files},seed=SEED,
                fit=list(FIT+edge.FIT),cal=list(CAL+edge.CAL),test=list(TEST+edge.TEST),
                epochs=[DET_EPOCHS,GROUND_EPOCHS],steps=STEPS)


def edge_fp(high,labels,t):
    return {k:int(((labels==k)&(high>=t)).sum()) for k in BANDS}


def metrics(pred,ids,t):
    stats = summarize(pred,t,ids)
    return {k:v['wrong' if k=='empty' else 'typed'] for k,v in stats.items()
            if k in ('cow','pig','sheep','moving','near_sheep','far','empty')}


def calibration(visual,cls,cache,neg):
    pred = predict(visual.verifier,cls,cache,visual.alpha)
    ids = groups(cache)
    high = scores(visual.verifier,neg)[1]
    def entry(t):
        m = metrics(pred,ids,t)
        fail = edge_fp(high,neg[-1],t)
        frac = lambda k: m[k]/ids[k].sum()
        recall = np.mean([frac(k) for k in ('cow','pig','sheep','moving','far')])
        value = float(recall - .65*frac('empty') - .55*sum(fail.values())/len(high))
        return dict(threshold=t,score=value,native=m,background=fail)
    return [entry(t) for t in (.2,.25,.3,.35,.4,.45,.5,.55,.6,.65)]


def ground_batch(data,rng):
    images,bands = data
    inds = np.concatenate([rng.choice(np.where(bands==k)[0],size=n)
        for k,n in [('drop',24),('level',12),('animal',8),('stone',3),('hill',3),('flower',3),('birch',3)]])
    x = images[inds].float()
    flip = rng.random(len(x))<.5
    x[flip] = x[flip].flip(2)
    x *= torch.tensor(rng.uniform(.68,1.18,(len(x),1,1,1)),dtype=torch.float32)
    return x.clamp(0,255).byte(),torch.tensor(bands[inds]=='drop',dtype=torch.float32)


@torch.no_grad()
def ground_scores(model,data):
    model.eval()
    return torch.cat([model(x).sigmoid() for x in data[0].split(64)]).numpy()


def ground_stats(prob,bands,t):
    def rate(mask):
        return float((prob[mask]>=t).mean())
    hit = rate(bands=='drop')
    flat = rate(bands=='level')
    animal = rate(bands=='animal')
    other = rate(~np.isin(bands,['drop','level','animal']))
    return dict(threshold=t,recall=hit,flat_fp=flat,animal_fp=animal,other_fp=other,
                score=hit-.45*flat-.55*animal-.35*other)


def train_detector(visual,cls,local,hard,cache,neg):
    det = visual.verifier
    opt = optimizer(det)
    for g in opt.param_groups:
        g['lr'] *= .5
    rng,aug = np.random.default_rng(SEED),np.random.default_rng(SEED+1)
    best = None
    for epoch in range(1,DET_EPOCHS+1):
        det.train()
        for p in det.features.parameters():
            p.requires_grad_(epoch>2)
        losses = []
        for i in range(1,STEPS+1):
            x,y = batch(rng,local)
            # Replace 12 of 32 background entries without changing class balance.
            assert not y[:32].any()
            x[aug.choice(32,12,replace=False)] = extra_batch(aug,hard)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(det(x),(y>0).float())
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite verifier loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(det.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i in (1,40,STEPS):
                print(f'TRAIN verifier epoch={epoch}/{DET_EPOCHS} step={i}/{STEPS} loss={np.mean(losses):.5f}',flush=True)
        choices = calibration(visual,cls,cache,neg)
        pick = max(choices,key=lambda r:(r['score'],-abs(.45-r['threshold'])))
        report('VERIFIER_CAL',epoch=epoch,loss=float(np.mean(losses)),**pick)
        if best is None or pick['score']>best['score']:
            best = dict(epoch=epoch,**pick)
            torch.save(dict(detector=det.state_dict(),species=cls.state_dict(),classes=LABELS,
                            resolution=128,threshold=pick['threshold'],alpha=visual.alpha,
                            selection=best),RUN/'candidate.pt')
    return best


def train_ground(fit,cal):
    torch.manual_seed(SEED+2)
    model = GroundNet()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = np.random.default_rng(SEED+2)
    best = None
    for epoch in range(1,GROUND_EPOCHS+1):
        model.train()
        losses = []
        for _ in range(32):
            x,y = ground_batch(fit,rng)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x),y)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite ground loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        prob = ground_scores(model,cal)
        pick = max([ground_stats(prob,cal[1],t) for t in (.2,.3,.4,.5,.6,.7,.8)],
                   key=lambda r:(r['score'],-abs(.5-r['threshold'])))
        report('GROUND_CAL',epoch=epoch,loss=float(np.mean(losses)),**pick)
        if best is None or pick['score']>best['score']:
            best = dict(epoch=epoch,**pick)
            torch.save(dict(model=model.state_dict(),selection=best),RUN/'ground.pt')
    return best


def validate():
    old,cls0,t0 = load_native(PARENT)
    new,cls,t = load_native(RUN/'candidate.pt')
    torch.set_num_threads(2)
    for k,v in cls.state_dict().items():
        assert torch.equal(v,cls0.state_dict()[k])
    assert old.alpha==new.alpha
    ground = GroundNet()
    state = torch.load(RUN/'ground.pt',map_location='cpu')
    ground.load_state_dict(state['model'])
    cutoff = state['selection']['threshold']
    result = dict(native={},background={},drop={},deployed=False)
    for seed in TEST+REPLAY:
        cache = prepare(old,(seed,))
        check_inference(new,cls,t,cache)
        result['native'][seed] = {}
        for name,net,head,cut in [('parent',old,cls0,t0),('fixed',new,cls,t0),('selected',new,cls,t)]:
            stats = summarize(predict(net.verifier,head,cache,net.alpha),cut,groups(cache))
            result['native'][seed][name] = stats
            print('VALIDATE',seed,name,'sheep',stats['sheep']['typed'],'empty FP',stats['empty']['wrong'],flush=True)
    for seed,animal in zip(edge.TEST,TEST):
        c = candidates(old,(seed,))
        before = scores(old.verifier,c)[1]
        after = scores(new.verifier,c)[1]
        stats = dict(parent=edge_fp(before,c[-1],t0),fixed=edge_fp(after,c[-1],t0),
                     selected=edge_fp(after,c[-1],t))
        result['background'][seed] = stats
        data = ground_data((seed,),(animal,))
        result['drop'][seed] = ground_stats(ground_scores(ground,data),data[1],cutoff)
        print('VALIDATE background',seed,stats,'ground',result['drop'][seed],flush=True)
    # No selection on these real-world clips. Measure both alerts and false stops.
    diagnostic = {}
    for seed in (8520,8521,8522,9130,9131,9132):
        path = BASE/'field_02'/str(seed)
        trace = [json.loads(s) for s in (path/'trace.jsonl').read_text().splitlines()]
        with np.load(path/'frames.npz') as z:
            x = torch.from_numpy(z['frames'])
        prob = ground_scores(ground,(x,None))
        assert len(trace)==len(prob)
        diagnostic[seed] = [dict(tick=r['tick'],action=r['action'],forward=bool(r['motion'].get('forward')),
                                y=r['xyz'][1],risk=float(p),alert=bool(p>=cutoff)) for r,p in zip(trace,prob)]
    (RUN/'drop_replay.json').write_text(json.dumps(diagnostic,indent=2))
    (RUN/'validation.json').write_text(json.dumps(result,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    guard()
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    info = config()
    visual,cls,t = load_native(PARENT)
    torch.set_num_threads(2)
    cls.requires_grad_(False)
    assert all(not p.requires_grad for p in visual.base.parameters())
    print('Preparing local RGB examples and mining frozen background candidates',flush=True)
    local = training_pools(prepare(visual,FIT),visual.verifier)
    hard = mine(visual)
    cache = prepare(visual,CAL)
    neg = candidates(visual,edge.CAL)
    fit,cal = ground_data(edge.FIT,FIT),ground_data(edge.CAL,CAL)
    info['patches'] = {k:len(v) for k,v in hard.items()}
    info['baseline'] = next(r for r in calibration(visual,cls,cache,neg) if r['threshold']==t)
    print('CHECK',info['patches'],info['baseline'],flush=True)
    if args.check:
        check_inference(visual,cls,t,cache)
        rng = np.random.default_rng(SEED)
        x,y = batch(rng,local)
        assert not y[:32].any()
        x[:12] = extra_batch(rng,hard)
        assert torch.isfinite(visual.verifier(x)).all()
        x,y = ground_batch(fit,rng)
        assert torch.isfinite(GroundNet()(x)).all()
        replay = temporal_replay()
        print('TEMPORAL',replay,flush=True)
        (edge.OUT/'temporal.json').write_text(json.dumps(replay,indent=2))
        CHECK.write_text(json.dumps(info,indent=2))
        print('CHECK_OK weights unchanged',flush=True)
        return
    assert info==json.loads(CHECK.read_text())
    RUN.mkdir()
    (RUN/'config.json').write_text(json.dumps(info,indent=2))
    best_det = train_detector(visual,cls,local,hard,cache,neg)
    guard()
    print('Starting separate ground classifier',flush=True)
    best_ground = train_ground(fit,cal)
    (RUN/'selection.json').write_text(json.dumps(dict(verifier=best_det,ground=best_ground),indent=2))
    guard()
    validate()
    assert config()['files']==info['files']
    print('COMPLETE offline only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
