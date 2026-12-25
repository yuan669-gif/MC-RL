"""Offline gate diagnostics and state-transition checks, no training."""
import csv
import json
import numpy as np
from close_hunt import distance,make_close_hunter
from check_active import obs
from active_hunt import BASE,guard

def run():
    guard()
    with (BASE/'range_samples.csv').open() as f:
        all_rows=list(csv.DictReader(f))
    for test in (False,True):
        for near in (True,False):
            rows=[r for r in all_rows if (int(r['seed']) in (9515,9517,8911))==test
                  and (float(r['dist'])<=2)==near]
            seen=[dict(r,**{k:float(r[k]) for k in ('cx','cy','w','h')}) for r in rows if r['kind']]
            old=sum(max(r['w'],r['h'])>=(9 if r['kind']=='chicken' else 12) for r in seen)
            new=sum(distance(r)<=2 for r in seen)
            print('held' if test else 'cal','near' if near else 'far',len(rows),'matched',len(seen),'old',old,'new',new)
    im=np.full((128,128,3),[165,119,124],np.uint8)
    red=im.copy()
    red[56:72,54:68]=[216,68,65]
    cand=dict(box=[48,48,80,80],cx=64,cy=64,w=32,h=32,kind='pig',obj=.76,aux=.83,mass=.88,
              wolf=0.,crop_wolf=0.,crop_prey=.8,score=.8)
    far=dict(cand,box=[56,56,72,72],w=16,h=16)
    scene=[far]
    ag=make_close_hunter(lambda frame:scene)
    def call(t,frame=im):
        row,m=ag.choose(dict(obs(frame),location_stats=dict(xpos=t*.05)),t)
        assert bool(m.get('attack'))==(row['action']=='attempt')
        json.dumps(row)
        return row
    assert call(0)['action']=='approach' and ag.pending is None
    scene[:]=[cand]
    assert call(4)['action']=='attempt'
    scene[:]=[far]
    assert call(8,red)['feedback']=='flash'
    for t in range(12,24,4):
        assert call(t)['action']=='approach'
    scene.clear()
    assert call(24)['action']=='drop_search'
    for t in range(28,48,4):
        a=call(t)
    assert a['action']!='drop_search'
    scene[:]=[dict(cand,wolf=.95,crop_wolf=.95)]
    assert call(48)['action']!='attempt'
    print('CLOSE OK')

if __name__=='__main__':
    run()
