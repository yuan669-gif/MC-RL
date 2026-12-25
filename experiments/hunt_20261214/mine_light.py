"""Read-only enhancement for fresh block faces. BC always receives raw RGB."""
import numpy as np

def enhance(im):
    gray=im.astype(np.float32).mean(-1)
    roi=gray[25:39,25:39]
    mid=float(np.median(roi))
    gain=min(9.,100/max(mid,1.))
    boosted=np.clip(gray*gain,0,255)
    patch=boosted[25:39,25:39]
    dark=patch<.65*np.median(patch)
    deep=float(dark.mean())
    spread=float(patch.std()/max(1.,patch.mean()))
    hint=mid>=6 and .05<=deep<=.35 and spread>=.28
    return boosted.astype(np.uint8),dict(gain=gain,dark=deep,spread=spread,hint=bool(hint))

if __name__=='__main__':
    from pathlib import Path
    import json,collections
    for s in (76031,76032,76034,76035,76037,76033,76038):
        d=Path(__file__).parent/'native_128'/('route10' if s<76034 else 'mine_collect04')/str(s)
        rows=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
        f=np.load(d/'demo.npz')['pov']
        c=collections.Counter()
        for i,r in enumerate(rows):
            if r['action']!='chop' or i and rows[i-1]['action']=='chop':continue
            kind=(r['ray'] or {}).get('type')
            if kind in ('stone','coal_ore'):
                c[kind,enhance(f[i])[1]['hint']]+=1
        print(s,c)
