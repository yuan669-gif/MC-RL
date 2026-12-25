from safe_hunt05 import SafeHunter,MissZones
from validate_hunt04 import OUT,guard,obs
from survive_day.survive_specs import SurviveDayEnvSpec
import json,numpy as np
guard()
assert 'sneak' in SurviveDayEnvSpec(9940,resolution=(128,128)).action_space.spaces
a=SafeHunter()
z=MissZones()
p=(0,64,0,179,10)
for t in [0,20]:
    z.pending=p
    z.resolve(t,'no_flash')
assert z.veto(40,(1,64,0,-179,10)) and not z.veto(40,(5,64,0,179,10))
assert not z.veto(240,p) and not z.veto(40,(0,64,0,5,10))
z.pending=p
z.resolve(44,'flash')
assert not z.veto(48,p)
for seed in [211,401,503]:
    folder=OUT/'course_search'/str(seed)
    frames=np.load(folder/'frames.npz')['frames']
    rows=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    if seed==211:
        for r in rows[112:121]:
            m=r['motion']
            m['camera']=np.array(m['camera'])
            a.terrain(r,m)
            if r['tick'] in (472,476,480):assert m.get('sneak') and not m.get('jump')
        for i in range(2):
            m=dict(forward=1,camera=np.zeros(2))
            a.terrain(dict(r),m)
        assert not m['forward']
        print('pre-fall guard and stall turn OK')
        continue
    a=SafeHunter()
    rejected=0
    swings=[]
    for im,r in zip(frames,rows):
        x,y,z=r['xyz']
        q,m=a.choose(dict(obs(im),location_stats=dict(xpos=x,ypos=y,zpos=z,pitch=r['pitch'],yaw=r['yaw'])),r['tick'])
        rejected+=q['zone_reject']
        if m.get('attack'):swings.append(q['tick'])
    print(seed,'rejected',rejected,'swings',swings)
    assert rejected>0
print('SAFE_OK')
