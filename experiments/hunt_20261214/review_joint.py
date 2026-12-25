"""Audit completed integrated diagnostics, preserving raw result.json."""
from pathlib import Path
from collections import Counter
import json,csv,numpy as np
out=Path(__file__).resolve().parent/'native_128/joint03'
seeds=[11,23,47,83,149,211,307,401,503,607]
data=[]
for seed in seeds:
    p=out/str(seed)
    if not (p/'result.json').is_file():continue
    r=json.loads((p/'result.json').read_text())
    assert r['seed']==seed and r['ticks']<=7200
    m=r['marks']
    rows=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
    assert rows[0]['tick']==0 and rows[0]['state']['log']==0 and not rows[0]['state']['wooden_sword']
    assert all(a['tick']<b['tick'] for a,b in zip(rows,rows[1:]))
    with np.load(p/'frames.npz') as z:
        assert len(z['ticks'])==len(z['frames']) and set(z['ticks'])<=set(x['tick'] for x in rows)
    for a in r['transitions']:
        assert a['end']<=r['limits'][a['phase']]
    times=dict(explore=m['explore'].get('dist32'),wood3=m['wood'].get('log3'),wood4=r['times'].get('log4'),
               placed=m['craft'].get('placed'),sword=m['tools'].get('sword'),pick=m['tools'].get('pickaxe'),
               wield=m['tools'].get('wield'),meat=m['hunt'].get('meat1'),held=m['eat'].get('hold'),ate=m['eat'].get('ate'))
    if times['ate'] and r['transitions'][-1]['reason']!='success':
        assert r['transitions'][-1]['phase']=='eat'
        corrected=json.loads(json.dumps(r))
        corrected['transitions'][-1].update(reason='success',end=times['ate'])
        corrected['times']['ate']=times['ate']
        (p/'corrected.json').write_text(json.dumps(corrected,indent=2))
    full=all(times.values()) and max(times['wield'],times['pick'])<=4200
    d=dict(seed=seed,**times,full=bool(full),ticks=r['ticks'],life=r['final']['life'],swings=sum(x['macro'] in ('attempt','unarmed') for x in rows))
    data.append(d)
    print(*d.values())
if data:
    print({k:sum(bool(d[k]) for d in data) for k in [*times,'full']})
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
