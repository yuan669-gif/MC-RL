"""Check pixel-area cutoffs, no attack override, and recorded swings."""
from tight_hunt import in_reach,make_tight_hunter
from active_hunt import BASE,guard
from check_active import obs
import json
import numpy as np

def run():
    guard()
    im=np.full((128,128,3),[165,119,124],np.uint8)
    for kind,limit in [('cow',50),('sheep',43),('pig',39),('chicken',24)]:
        for width in (limit-.01,limit,limit+1):
            d=dict(box=[64-width/2,64-width/2,64+width/2,64+width/2],
                   cx=64,cy=64,w=width,h=width,kind=kind,obj=.88,aux=.83,mass=.88,
                   wolf=0.,crop_wolf=0.,crop_prey=.8,score=.88)
            ag=make_tight_hunter(lambda im:[d])
            ag.hit=ag.last=0
            row,m=ag.choose(obs(im),4)
            assert bool(m.get('attack'))==(width>=limit)
            assert row['near']==(width>=limit)
            if width<limit:
                assert row['action']=='approach' and ag.pending is None
    for seed in (11,211,307,607):
        path=BASE/'course_hunt_close'/str(seed)/'trace.jsonl'
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        swings=[r for r in rows if r['action']=='attempt']
        print(seed,'old',len(swings),'remain',sum(in_reach(r['target']) for r in swings))
    print('TIGHT OK')

if __name__=='__main__':
    run()
