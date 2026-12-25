import json,numpy as np
from collections import Counter
from fix04 import Hunter,NewVision
from validate_hunt04 import OUT,guard,obs
from course_hunt04 import chase
guard()
print(chase.config()['seeds'])
vis=NewVision()
for seed,tick in [(9896,40),(9897,36)]:
    root=OUT/'live'/str(seed)
    a=Hunter(vis)
    rows={}
    for line,im in zip((root/'trace.jsonl').read_text().splitlines(),np.load(root/'frames.npz')['frames']):
        r=json.loads(line)
        t=r['tick']
        if t>84:break
        x,y,z=r['xyz']
        o=dict(obs(im),location_stats=dict(xpos=x,ypos=y,zpos=z,yaw=r['yaw'],pitch=r['pitch']))
        q,m=a.choose(o,t)
        rows[t]=q
        if t==tick or t==80:print(seed,t,q['action'],q['sky_reject'],q['wolf_boxes'],q.get('feedback'))
    assert rows[tick]['action']==('wolf_observe' if seed==9896 else 'look_again')
    if seed==9896:assert rows[80]['sky_reject'] and not rows[80]['seen']
counts=Counter()
with np.load(OUT/'9913/pairs.npz') as z:
    for im,bg,k,red in zip(z['im'],z['bg'],z['kind'],z['red']):
        for frame,key in [(im,str(k))]+([] if red else [(bg,'empty')]):
            q,m=Hunter(vis).choose(obs(frame),0)
            counts[key]+=1
            counts[key+'_swing']+=int(bool(m.get('attack')))
            counts[key+'_sky']+=q['sky_reject']
            if key in ('wolf','empty'):assert not m.get('attack')
print(counts)
