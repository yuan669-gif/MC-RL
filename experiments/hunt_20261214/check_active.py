"""No game or training: deterministic action transitions, then recorded RGB smoke."""
from course_active import *
from active_hunt import Vision,red_change,colors

def obs(im):
    return dict(pov=im,inventory={'wooden_sword':1},equipped_items={'mainhand':{'type':'wooden_sword'}})

def run_checks():
    guard()
    im=np.full((128,128,3),[165,119,124],np.uint8)
    red=im.copy()
    red[56:72,54:68]=[216,68,65]
    cand=dict(box=[48,48,80,80],cx=64,cy=64,w=32,h=32,kind='pig',obj=.76,aux=.83,mass=.88,
              wolf=0.,crop_wolf=0.,crop_prey=.8,score=.8)
    assert red_change(colors(red)['red'],red,cand['box']) is None
    ag=ActiveHunter(lambda im:[cand])
    def call(t,frame=im):
        row,m=ag.choose(dict(obs(frame),location_stats=dict(xpos=t*.05)),t)
        json.dumps(row)
        assert bool(m.get('attack'))==(row['action']=='attempt')
        return row
    assert call(0)['action']=='attempt'
    assert call(4,red)['feedback']=='flash'
    assert call(8)['evidence']>.8
    ag=ActiveHunter(lambda im:[cand])
    trials=[call(t) for t in range(0,41,4)]
    assert [r['tick'] for r in trials if r['action']=='attempt']==[0,16,32]
    assert trials[-1]['action']=='miss_limit'
    ag=ActiveHunter(lambda im:[dict(cand,wolf=.9)])
    assert call(0)['action']=='avoid_wolf'
    ag=ActiveHunter(lambda im:[])
    for t in range(0,200,4):call(t)
    vision=Vision()
    for seed in (9511,9513,9516):
        with np.load(BASE/'hunt_crop_01'/str(seed)/'pairs.npz') as z:
            ag=ActiveHunter(vision)
            cnt=Counter(call(t*4,frame)['action'] for t,frame in enumerate(z['pov']))
            print(seed,cnt)
    print('CHECK OK',config()['budget'])
if __name__=='__main__':run_checks()
