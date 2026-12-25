"""Exercise actual controller state transitions on repeated lake and prey frames."""
import numpy as np
from feedback_hunt import make_feedback_hunter, MissMemory, appearance
from check_active import obs
from active_hunt import BASE,guard

def run():
    guard()
    lake=np.load(BASE/'course_hunt_07/307/frames.npz')['frames'][272//4]
    ag=make_feedback_hunter()
    log=[ag.choose(obs(lake),t)[0] for t in range(0,36,4)]
    assert log[0]['action']=='attempt' and log[2]['feedback']=='no_flash'
    assert all(r['action']!='attempt' and r['memory_skips'] for r in log[3:])
    cand=dict(box=[48,48,80,80],cx=64,cy=64,w=32,h=32,kind='pig',obj=.76,aux=.83,mass=.88,
              wolf=0.,crop_wolf=0.,crop_prey=.8,score=.8)
    ag=make_feedback_hunter(lambda frame:[cand])
    im=np.full((128,128,3),[165,119,124],np.uint8)
    sig=appearance(im,cand['box'])
    for t in range(0,36,4):
        row,m=ag.choose(dict(obs(im),location_stats=dict(xpos=t*.05)),t)
        assert bool(m.get('attack'))==(t in (0,16,32))
    assert ag.memory.reject(36,(2,0),sig)
    assert not ag.memory.reject(36,(23,0),sig)
    assert not ag.memory.reject(1040,(2,0),sig)
    ag.memory.record(40,(2,0),sig,'flash')
    assert not ag.memory.reject(44,(2,0),sig)
    wolf=dict(cand,wolf=.9,crop_wolf=.9)
    cow=dict(cand,box=[80,48,120,80],cx=100,kind='cow')
    ag=make_feedback_hunter(lambda frame:[cow,wolf])
    ag.hit=10
    row,m=ag.choose(obs(im),20)
    assert row['action']=='aim_clear' and not m['attack'] and m['camera'][1]>0
    assert not ag.avoid
    print('MEMORY OK')

if __name__=='__main__':
    run()
