"""Training-only dataset quality checks; no evaluation observation access."""
import hashlib,json
from pathlib import Path
import numpy as np
from mc_rl.hunting import ACTIONS

def assess(labels,kind,meat_gain,max_turn_run=12):
    names=[ACTIONS[int(i)] for i in labels];run=longest=0
    for name in names:
        run=run+1 if name.startswith(('turn_','look_')) else 0;longest=max(longest,run)
    reasons=[]
    if not names:reasons.append('empty')
    if kind!='search' and meat_gain<=0:reasons.append('no_meat_acquired')
    if longest>max_turn_run:reasons.append('continuous_turning')
    if kind!='search' and not any(n in ('forward','forward_jump','attack') for n in names):reasons.append('no_progress_action')
    return dict(accepted=not reasons,reasons=reasons,longest_camera_run=longest)

def prepare(source,out,split_path):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    split=json.loads(Path(split_path).read_text());mapping={int(seed):part for part in ('train','validation') for seed in split[part]}
    rows=json.loads((source/'diagnostics.json').read_text());report=[]
    for row in rows:
        seed=int(row['seed']);f=source/f'hunt_{seed}.npz'
        if seed not in mapping or not f.exists():continue
        with np.load(f) as arrays:data={k:arrays[k] for k in arrays.files}
        kind=('animal','animal','pickup','search')[seed%4]
        quality=assess(data['labels'],kind,row['meat']);record=dict(seed=seed,partition=mapping[seed],kind=kind,**quality)
        if quality['accepted']:
            dest=out/mapping[seed];dest.mkdir(exist_ok=True)
            np.savez_compressed(dest/f.name,**data)
            record['samples']=len(data['labels']);record['attack_positives']=int(data['ready'].sum())
        report.append(record)
    (out/'quality_report.json').write_text(json.dumps(report,indent=2))
    (out/'split.json').write_text(json.dumps(split,indent=2))
    for part in ('train','validation'):
        good=[r for r in report if r['partition']==part and r['accepted']]
        if sum(r['attack_positives'] for r in good)<(12 if part=='train' else 4):raise RuntimeError('Insufficient accepted attack samples in '+part)
        if not {'animal','pickup','search'} <= {r['kind'] for r in good}:raise RuntimeError('Missing accepted scene type in '+part)
    return report
