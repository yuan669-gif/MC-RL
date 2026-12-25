from bark04 import *
from cross04 import load_legacy,RUN
from fix04 import NewVision
from mine_hard04 import inputs,OUT,guard,obs
from collections import Counter
import json
from active_hunt import digest
guard()
net=FrozenTrunkSignal(WOOD)
vis=NewVision()
old=load_legacy()
n=Counter()
for seed,i,split,group,im,pitch,red in inputs():
    raw=vis(im)
    o=dict(obs(im),location_stats=dict(pitch=pitch))
    factory=lambda _:list(map(dict,raw))
    a=CrossHunter(factory,old).choose(o,0)[0]
    b=BarkHunter(factory,old,net).choose(o,0)[0]
    if seed in (9912,9913):
        assert a['action']==b['action'],(seed,i,group)
        if group=='wolf':assert b['action']!='attempt'
    if a['action']=='attempt':n[str(seed)+'_before']+=1
    if b['action']=='attempt':n[str(seed)+'_after']+=1
    if seed==9913 and red and b['action']=='attempt':n['red']+=1
print(n)
assert n['9943_before']==2 and n['9943_after']==0 and n['9913_after']==176
for seed in [47,503,211,9896,9897]:
    p=OUT/('course' if seed<1000 else 'live')/str(seed)
    frames=np.load(p/'frames.npz')['frames']
    a=BarkHunter(vis,old,net)
    removed=[]
    for r in map(json.loads,(p/'trace.jsonl').read_text().splitlines()):
        t=r['tick']
        x,y,z=r['xyz']
        o=dict(obs(frames[t//4]),location_stats=dict(xpos=x,ypos=y,zpos=z,pitch=r['pitch'],yaw=r['yaw']))
        q,m=a.choose(o,t)
        if r['action']=='attempt' and q['bark_boxes']:removed.append(t)
        if q['action'] in ('wolf_observe','track_pink','hold_track'):assert not m.get('attack')
        if seed==9896 and t==40:assert q['action']=='wolf_observe'
        if seed==9897 and t==36:assert q['action']=='look_again'
    print(seed,removed)
    if seed==47:assert len(removed)>=9
v=RUN/'weights/visual.pt'
base=torch.load(v,map_location='cpu',weights_only=False)['base_checkpoint']
from pathlib import Path
base=Path(base)
(OUT/'bark_gate.json').write_text(json.dumps(dict(counts=n,weights={str(p):digest(p) for p in (v,base,WOOD,OUT/'best.pt')},code=digest(OUT.parents[1]/'bark04.py')),indent=2))
