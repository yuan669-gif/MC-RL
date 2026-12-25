"""Check the saved checkpoint without fitting on either evaluation set."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from hunt_probe import HERE, guard
from flock_model import load_flock
from collect_background import OUT, FRESH, CAL
from flock_data import VALID, RETAIN
from species_calibration import prepare, predict, calibrate, evaluate, NAMES

RUN = HERE/'flock_train_02'


def main():
    guard()
    info = json.loads((RUN/'config.json').read_text())
    result = json.loads((RUN/'validation.json').read_text())
    entries = list(map(json.loads,(RUN/'history.jsonl').read_text().splitlines()))
    assert [r['epoch'] for r in entries]==list(range(1,info['epochs']+1))
    choice = max(entries,key=lambda r:r['score'])
    assert choice==json.loads((RUN/'selection.json').read_text())
    assert choice['epoch']==result['epoch']
    seeds = sum(info['splits'].values(),[])
    assert len(set(seeds))==len(seeds)
    for seed,digest in info['hashes'].items():
        assert hashlib.sha256((OUT/f'world_{seed}.npz').read_bytes()).hexdigest()==digest
    visual,threshold,_,_ = load_flock(RUN/'candidate.pt')
    cal = predict(visual.verifier,prepare(visual,CAL))
    gates,score = calibrate(cal)
    assert gates==choice['thresholds']==result['thresholds'] and np.isclose(score,choice['score'])
    assert evaluate(cal,gates)==choice['calibration']
    rows = []
    for field,worlds in [('validation',VALID+RETAIN),('fresh',FRESH)]:
        cache = prepare(visual,worlds)
        p = predict(visual.verifier,cache)
        for name,t in [('uniform',threshold),('background_veto',dict.fromkeys(gates,threshold)),('per_species',gates)]:
            assert evaluate(p,t)==result[field][name]
        covered = set(cache['index'][cache['hit']])
        for i,(seed,idx,group,_,_) in enumerate(cache['data']):
            k = NAMES[p['kind'][i]]
            truth = NAMES[p['truth'][i]]
            s = float(p['score'][i])
            ok = k in gates and s>=gates[k]
            if truth=='empty':
                reason = 'false_alarm' if ok else 'correct_rejection'
            elif i not in covered:
                reason = 'missing_proposal'
            elif not p['hit'][i]:
                reason = 'wrong_peak'
            elif k=='empty':
                reason = 'background_class'
            elif not ok:
                reason = 'below_threshold'
            elif k!=truth:
                reason = 'wrong_species'
            else:
                reason = 'correct'
            rows.append(dict(split=field,world=seed,index=idx,group=group,truth=truth,top_class=k,
                             score=s,hit=bool(p['hit'][i]),accepted=ok,reason=reason))
        for group in ('cow','pig','small','sheep','empty'):
            c = Counter(r['reason'] for r in rows if r['split']==field and group in (r['group'],r['truth']))
            print(field,group,dict(c))
    out = HERE/'flock_audit_02'
    out.mkdir(exist_ok=True)
    with (out/'frames.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('MATCH',len(rows),choice['epoch'],gates)


if __name__=='__main__':
    main()
