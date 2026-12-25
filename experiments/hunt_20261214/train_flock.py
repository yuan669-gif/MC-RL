"""Fine-tune the verifier alone. Selection uses validation maps only."""
import argparse
import json
import random
import numpy as np
import torch
from torch.nn import functional as F
from hunt_probe import HERE,guard,load_models
from flock_data import TRAIN,VALID,FIELD,RETAIN,training_pools,examples
from flock_model import expand_verifier,cache_validation,measure,ratio,display


def select(stats,base):
    stable = all(ratio(stats,key)>=ratio(base,key)-.05 for key in ('cow','pig','near'))
    stable &= ratio(stats,'empty','wrong')<=ratio(base,'empty','wrong')
    stable &= stats['empty']['high_wrong']<=base['empty']['high_wrong']
    gain = ratio(stats,'small')>ratio(base,'small')
    score = sum(ratio(stats,key)*weight for key,weight in
                [('small',3),('later',2),('early',1),('near',1),('cow',1),('pig',1)])
    score -= 2*ratio(stats,'empty','wrong')
    return bool(stable and gain),score


def batch(pools,rng):
    images,labels = [],[]
    for name,count,label in [('background',23,0),('paired',6,0),('field',3,0),
                             ('cow',10,1),('pig',10,2),('small',5,3),
                             ('early',2,3),('near',2,3),('later',3,3)]:
        images.append(pools[name][rng.integers(len(pools[name]),size=count)])
        labels.extend([label]*count)
    images = np.concatenate(images).astype(np.float32)
    flip = rng.random(len(images))<.5
    images[flip] = images[flip,:,::-1]
    images *= rng.uniform(.88,1.12,(len(images),1,1,1))
    return torch.from_numpy(images.clip(0,255).astype(np.uint8)),torch.tensor(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--out',default='flock_train_01')
    args = parser.parse_args()
    guard()
    rng = np.random.default_rng(20261214)
    random.seed(20261214)
    torch.manual_seed(20261214)
    torch.set_num_threads(2)
    visual,threshold,_,_ = load_models()
    pools,worlds = training_pools()
    counts = {k:len(v) for k,v in pools.items()}
    print('PATCHES',counts,flush=True)
    counts_by_map = {}
    for seed in TRAIN+VALID:
        kinds = [r[0] for r in examples(seed)]
        counts_by_map[seed] = {k:kinds.count(k) for k in sorted(set(kinds))}
    print('FRAMES',counts_by_map,flush=True)
    cache = cache_validation(visual)
    baseline = measure(visual.verifier,threshold,cache)
    print('BASELINE',display(baseline),flush=True)
    print('PROPOSAL_COVERAGE',{k:(v['covered'],v['n']) for k,v in baseline.items() if '/' not in k},flush=True)
    manifest = dict(replay=worlds,train=TRAIN,field_negatives=FIELD,validation=VALID,
                    retention=RETAIN,counts=counts,frames=counts_by_map,baseline=baseline,
                    threshold=threshold,alpha=visual.alpha,epochs=args.epochs)
    expand_verifier(visual)
    net = visual.verifier
    if args.check:
        with torch.no_grad():
            x,y = batch(pools,rng)
            assert net(x).shape==(64,4) and torch.isfinite(F.cross_entropy(net(x),y))
        (HERE/'flock'/'preflight.json').write_text(json.dumps(manifest,indent=2))
        print('CHECK_OK no gradient updates')
        return
    reference = json.loads((HERE/'flock'/'preflight.json').read_text())
    assert json.loads(json.dumps(manifest))==reference
    out = HERE/args.out
    out.mkdir()
    (out/'config.json').write_text(json.dumps(manifest,indent=2))
    opt = torch.optim.AdamW([dict(params=net.kind.parameters(),lr=8e-4),
                             dict(params=net.pool.parameters(),lr=1e-4),
                             dict(params=net.features.parameters(),lr=3e-5)],weight_decay=1e-4)
    best = None
    for epoch in range(1,args.epochs+1):
        net.train()
        for p in net.features.parameters():
            p.requires_grad_(epoch>=4)
        losses = []
        for step in range(1,121):
            x,y = batch(pools,rng)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x),y)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.item())
            if step in (1,60,120):
                print(f'TRAIN epoch {epoch}/{args.epochs} step {step}/120 loss {np.mean(losses):.5f}',flush=True)
        stats = measure(net,threshold,cache)
        passed,score = select(stats,baseline)
        entry = dict(epoch=epoch,loss=float(np.mean(losses)),validation=stats,
                     selection_score=score,eligible=passed)
        with (out/'history.jsonl').open('a') as f:
            f.write(json.dumps(entry)+'\n')
        rank = (passed,score)
        if best is None or rank>best:
            best = rank
            torch.save(dict(verifier_state_dict=net.state_dict(),threshold=threshold,alpha=visual.alpha,
                            classes=['background','cow','pig','sheep'],**entry),out/'candidate.pt')
            (out/'selection.json').write_text(json.dumps(entry,indent=2))
        print('VALID',epoch,display(stats),'eligible',passed,flush=True)
    print('COMPLETE candidate only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
