"""Read-only validation checks followed by a threshold comparison on saved predictions."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

root=Path(__file__).resolve().parent
d=root/'native_128'

p=d/'transfer_01'
load=lambda f:json.loads(f.read_text())
cfg=load(p/'config.json')
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert digest(root/'train_mobs.py')==cfg['code']
assert all(digest(d/f)==v for f,v in cfg['hashes'].items())
assert all(digest(root.parents[1]/f)==v for f,v in load(d/'field_01/config.json')['files'].items())
for a in cfg['arms']:
 r=[json.loads(l) for l in (p/a/'history.jsonl').read_text().splitlines()]
 assert [(x['phase'],x['epoch']) for x in r]==[(s,i+1) for s,n in [('warm',3),('fine_tune',7)] for i in range(n)]
 assert all(np.isfinite(v) for x in r for v in x['loss'])
 for k,m in [('detector','detection_score'),('species','species_score')]:
  x=max(r[3:],key=lambda x:x[m]); sel=load(p/a/'selection.json')[k]
  assert (x['epoch'],x[m])==(sel['epoch'],sel['score'])
 print(a,digest(p/a/'candidate.pt'))
data=load(p/'validation.json')
rows=list(csv.DictReader((p/'frames.csv').open()))
assert len(rows)==len(set((x['seed'],x['frame'],x['model'],x['mode']) for x in rows))==663*6
for seeds in [('9030','9031'),('8910','8911')]:
 for name in ['baseline_selected','local_only_selected','public_then_local_selected','public_then_local_fixed']:
  cs=[data[s][name] for s in seeds]
  print(seeds,name,' '.join(f"{k}={sum(c[k]['wrong' if k in ('empty','wall','open') else 'typed'] for c in cs)}/{sum(c[k]['n'] for c in cs)}" for k in ('cow','pig','sheep','near_sheep','far_sheep','red_phase','moving','wall','open','empty')))
  print('animal wrong location',sum(c[k]['wrong'] for c in cs for k in ('cow','pig','sheep')))

table = []
for name in ['baseline','local_only','public_then_local']:
    for cutoff in (.45,.55):
        items = [r for r in rows if r['seed'] in ('9030','9031') and r['model']==name and r['mode']=='fixed']
        assert len(items)==519 and all(float(r['alpha'])==.18 for r in items)
        counts = {'model':name,'cutoff':cutoff}
        passed = [r for r in items if float(r['score'])>=cutoff]
        for k in ['cow','pig','sheep']:
            counts[k] = sum(r['truth']==k and r['hit']=='True' and r['kind']==k for r in passed)
        counts['background_fp'] = sum(r['truth']=='empty' for r in passed)
        counts['wrong_location'] = sum(r['truth']!='empty' and r['hit']=='False' for r in passed)
        table.append(counts)
with (p/'thresholds.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=table[0])
    w.writeheader()
    w.writerows(table)
