"""Offline action and recorded-observation regression checks, no simulator."""
import json
import numpy as np
from active_hunt import Vision, BASE, guard
from chase_hunt import ChaseHunter
from check_active import obs

def run():
    guard()
    frame=np.full((128,128,3),[165,119,124],np.uint8)
    cand=dict(box=[48,48,80,80],cx=64,cy=64,w=32,h=32,kind='pig',obj=.76,aux=.83,mass=.88,
              wolf=0.,crop_wolf=0.,crop_prey=.8,score=.8)
    wolf=dict(cand,wolf=.9,crop_wolf=.85)
    for det,allow in (([cand],True),([wolf],False),([cand,wolf],False),
                      ([dict(wolf,obj=.21)],False),([cand,dict(wolf,obj=.21)],True)):
        ag=ChaseHunter(lambda im:det)
        a,m=ag.choose(obs(frame),0)
        assert bool(m.get('attack'))==allow
    ag=ChaseHunter(lambda im:[wolf])
    seq=[]
    for t in range(0,132,4):
        a,m=ag.choose(dict(obs(frame),location_stats={'yaw':(t//4%12)*30.,'pitch':8.}),t)
        assert not m.get('attack')
        seq.append(a['action'])
    assert 'explore' in seq
    vision=Vision()
    for seed,start,end in [(211,0,164),(607,0,124),(307,380,472),(401,600,668)]:
        path=BASE/'course_hunt_06'/str(seed)
        ag=ChaseHunter(vision)
        rows=[json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
        frames=np.load(path/'frames.npz')['frames']
        for t in range(start,end,4):
            r=rows[t//4]
            loc=dict(zip(('xpos','ypos','zpos'),r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
            a,m=ag.choose(dict(obs(frames[t//4]),location_stats=loc),t)
            json.dumps(a)
            if r['action']=='avoid_wolf':
                print(seed,t,a['action'],a.get('ignored_wolf_boxes'),a.get('wolf_skip'))
                if seed==211 and t in (60,152):
                    assert a['action'] in ('aim','approach','attempt','observe','pursue','pickup')
    print('CHASE OK')

if __name__=='__main__':
    run()
