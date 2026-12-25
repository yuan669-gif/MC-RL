"""Offline only: first frame in each continuous attack, before cracking."""
from pathlib import Path
import numpy as np,json
from collections import Counter
root=Path(__file__).resolve().parent/'native_128'
totals=Counter()
for seed in (76031,76032,76034,76035,76037,76033,76038):
    d=root/('route10' if seed<76034 else 'mine_collect04')/str(seed)
    rows=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
    with np.load(d/'demo.npz') as f:frames=f['pov']
    c=Counter()
    for i,r in enumerate(rows):
        if r['action']!='chop' or (i and rows[i-1]['action']=='chop'):continue
        typ=(r['ray'] or {}).get('type')
        if typ not in ('stone','coal_ore'):continue
        patch=frames[i,25:39,25:39].astype(float).mean(-1)
        score=patch.std()/max(1.,patch.mean())
        c[typ]+=1
        if score>=.28:c[typ+'_flagged']+=1
    print(seed,dict(c))
    if seed in (76033,76038):totals.update(c)
print('validation',dict(totals))
