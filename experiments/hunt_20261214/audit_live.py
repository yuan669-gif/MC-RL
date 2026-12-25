"""Offline comparison only, never used for decisions."""
import sys,json,itertools
from pathlib import Path
import numpy as np
DATA=Path(__file__).resolve().parent/'native_128'
for seed in [76033,76038]:
    for folder in ['route10' if seed==76033 else 'mine_collect04',sys.argv[1]]:
        d=DATA/folder/str(seed)
        r=json.loads((d/'result.json').read_text())
        rows=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
        student='state' in rows[0]
        pos=np.array([[x['state'][k] for k in 'xyz'] if student else x['xyz'] for x in rows])
        frames=np.load(d/('frames.npz' if student else 'demo.npz'))['frames' if student else 'pov']
        assert len(rows)==len(frames)
        delta=np.abs(np.diff(frames.astype(np.int16),axis=0)).mean((1,2,3))
        walk=[i for i,x in enumerate(rows[:-1]) if x['action']=='walk']
        moved=sum(np.linalg.norm(pos[i+1]-pos[i])>.15 for i in walk)
        seq=[(len(list(g)),k) for k,g in itertools.groupby(x['action'] for x in rows)]
        print(seed,folder,'marks',r['marks'],'max depth',round(pos[0,1]-pos[:,1].min(),2),'walk',moved,len(walk),'static frames',sum(delta<1))
        print('first',' '.join(f'{k}*{n}' for n,k in seq[:14]),'longest',sorted(seq,reverse=True)[:3])
        if student:
            print('actions',r['actions'])
            for i in sorted(set([0, min(len(rows)-1,24),len(rows)//2,len(rows)-1])):
                s=rows[i]['state']
                print(i*4,rows[i]['action'],*[round(s[k],2) for k in ['x','y','z','pitch','yaw','life','dirt','cobblestone']],s['hand'],round(frames[i].mean(),1))
