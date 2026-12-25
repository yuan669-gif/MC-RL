from course_recover05 import Hunter,field,OUT
from validate_hunt04 import obs
import json,numpy as np
from collections import Counter
field.guard()
a=Hunter()
for seed in [401,211,11]:
    p=OUT.parent/'course'/str(seed)
    frames=np.load(p/'frames.npz')['frames']
    swings=[]
    c=Counter()
    for r in map(json.loads,(p/'trace.jsonl').read_text().splitlines()):
        t=r['tick']
        x,y,z=r['xyz']
        o=dict(obs(frames[t//4]),location_stats=dict(xpos=x,ypos=y,zpos=z,yaw=r['yaw'],pitch=r['pitch']))
        q,m=a.choose(o,t)
        if m.get('attack'):swings.append(t)
        c.update([q['action']])
        c['guard']+=bool(q.get('edge_guard'))
        c['pink']+=bool(q.get('pink_step'))
    print(seed,swings,[c[k] for k in ('guard','pink','collect_pass')])
    if seed==401:assert not any(524<=t<=656 for t in swings) and any(t>=928 for t in swings)
    a=Hunter()
p=field.BASE/'hunt04/course_search/211'
frames=np.load(p/'frames.npz')['frames']
for r in map(json.loads,(p/'trace.jsonl').read_text().splitlines()):
    t=r['tick']
    if 472<=t<=480:
        a.view=frames[t//4]
        a.terrain(r,r['motion'])
        assert r['motion'].get('sneak')
print('edge OK')
with np.load(field.BASE/'hunt04/9913/pairs.npz') as z:
    c=Counter()
    for k,im in zip(z['kind'],z['im']):
        b=type(a)(a.vision,(a.legacy,a.threshold),a.wood)
        q,m=b.choose(obs(im),0)
        c[str(k)]+=int(m.get('attack',0))
    print(c)
    assert not c['wolf'] and c['cow']>=36
