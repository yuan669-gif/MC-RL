"""Fit RGB verifier; select epoch and thresholds only on calibration worlds."""
import argparse
import json
import numpy as np
import torch
from hunt_probe import HERE, guard, load_models
from flock_model import load_flock
from flock_data import VALID, RETAIN
from collect_background import CAL, FRESH, OUT
from species_calibration import NAMES, prepare, predict, evaluate, calibrate
from background_pools import build, batch, loss_for, PARENT
from train_flock import select

RUN = HERE/'flock_train_02'
EPOCHS = 16


def show(metrics):
    text = [f"{k}={metrics[k]['typed']}/{metrics[k]['n']}" for k in NAMES[1:]]
    return ' '.join(text+[f"empty_FP={metrics['empty']['wrong']}/{metrics['empty']['n']}"])


def compare(cache,original,parent,candidate,thresholds):
    base = evaluate(predict(original,cache),.17)
    prev = evaluate(predict(parent,cache),.17)
    pred = predict(candidate,cache)
    return dict(original=base,previous=prev,uniform=evaluate(pred,.17),
                background_veto=evaluate(pred,{name:.17 for name in NAMES[1:]}),
                per_species=evaluate(pred,thresholds))


def report(visual,threshold):
    original,_,_,_ = load_models()
    parent,_,_,_ = load_flock(PARENT)
    final,_,_,_ = load_flock(RUN/'candidate.pt')
    chosen = json.loads((RUN/'selection.json').read_text())
    thresholds = chosen['thresholds']
    val = compare(prepare(visual,VALID+RETAIN),original.verifier,parent.verifier,
                  final.verifier,thresholds)
    fresh = compare(prepare(visual,FRESH),original.verifier,parent.verifier,
                    final.verifier,thresholds)
    assert threshold==.17
    reference = json.loads((PARENT.parent/'config.json').read_text())['baseline']
    for key,m in reference.items():
        for field in ('n','localized','wrong','high_wrong'):
            assert val['original'][key][field]==m[field],(key,field)
    gate,_ = select(val['per_species'],reference)
    typed = all(val['per_species'][k]['typed']>=val['original'][k]['typed'] for k in ('cow','pig'))
    summary = dict(epoch=chosen['epoch'],thresholds=thresholds,validation=val,fresh=fresh,
                   previous_gate=gate,retained_cow_pig_classification=typed,deployed=False)
    (RUN/'validation.json').write_text(json.dumps(summary,indent=2))
    for key,metrics in [('VALIDATION',val),('FRESH',fresh)]:
        for method,values in metrics.items():
            print(key,method,show(values),flush=True)
    print('Previous localization gate:',gate,'cow/pig class retention:',typed,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    guard()
    rng = np.random.default_rng(20261215)
    torch.manual_seed(20261215)
    visual,threshold,_,_ = load_flock(PARENT)
    torch.set_num_threads(2)
    pools,info = build(visual)
    print('FIT',info['counts'],'false peaks',info['fit_false_positives'],'/',info['fit_empty'],flush=True)
    calib = prepare(visual,CAL)
    net = visual.verifier
    before = predict(net,calib)
    levels,_ = calibrate(before)
    control = evaluate(before,threshold)
    info.update(epochs=EPOCHS,initial_calibration=control,initial_thresholds=levels)
    print('CALIBRATION PREVIOUS',show(control),flush=True)
    info = json.loads(json.dumps(info))
    check = OUT/'preflight.json'
    if args.check:
        x,y = batch(pools,rng)
        with torch.no_grad():
            assert torch.isfinite(loss_for(net(x),y))
        assert set(levels)==set(NAMES[1:]) and y.shape==(70,)
        print('CALIBRATION PREVIEW',levels,show(evaluate(before,levels)))
        check.write_text(json.dumps(info,indent=2))
        print('CHECK_OK no gradient updates')
        return
    assert info==json.loads(check.read_text()),'inputs changed since preflight'
    RUN.mkdir()
    (RUN/'config.json').write_text(json.dumps(info,indent=2))
    opt = torch.optim.AdamW([dict(params=net.kind.parameters(),lr=3e-4),
                             dict(params=net.pool.parameters(),lr=7e-5),
                             dict(params=net.features.parameters(),lr=2e-5)],weight_decay=1e-4)
    best = -np.inf
    for epoch in range(1,EPOCHS+1):
        net.train()
        for parameter in net.features.parameters():
            parameter.requires_grad_(epoch>=3)
        losses = []
        for step in range(1,121):
            x,y = batch(pools,rng)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(net(x),y)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.item())
            if step in (1,60,120):
                print(f'TRAIN epoch {epoch}/{EPOCHS} step {step}/120 loss {np.mean(losses):.5f}',flush=True)
        pred = predict(net,calib)
        levels,score = calibrate(pred)
        stats = evaluate(pred,levels)
        entry = dict(epoch=epoch,loss=float(np.mean(losses)),score=score,thresholds=levels,
                     calibration=stats,uniform=evaluate(pred,threshold))
        with (RUN/'history.jsonl').open('a') as f:
            f.write(json.dumps(entry)+'\n')
        if score>best:
            best = score
            torch.save(dict(verifier_state_dict=net.state_dict(),threshold=threshold,
                            alpha=visual.alpha,classes=['background','cow','pig','sheep'],
                            **entry),RUN/'candidate.pt')
            (RUN/'selection.json').write_text(json.dumps(entry,indent=2))
        print('CALIBRATION',epoch,levels,show(stats),flush=True)
    print('Running final offline validation. Keep window open.',flush=True)
    report(visual,threshold)
    print('COMPLETE offline only. No automatic deployment.',flush=True)


if __name__=='__main__':
    main()
