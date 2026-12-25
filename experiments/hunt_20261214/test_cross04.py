from cross04 import CrossHunter,load_legacy
from fix04 import Hunter,NewVision,wolf
from mine_hard04 import inputs,ROOT,OUT,guard,obs
from collections import Counter
import json,numpy as np
guard()
vis=NewVision()
old=load_legacy()
n=Counter()
def frame(im,r):
    x,y,z=r['xyz']
    return dict(obs(im),location_stats=dict(xpos=x,ypos=y,zpos=z,pitch=r['pitch'],yaw=r['yaw']))
with (ROOT/'replay.jsonl').open('w') as f:
    for seed,i,split,group,im,pitch,red in inputs():
        raw=vis(im)
        o=dict(obs(im),location_stats=dict(pitch=pitch))
        acts=[]
        for a in (Hunter(lambda _:list(map(dict,raw))),CrossHunter(lambda _:list(map(dict,raw)),old)):
            q,m=a.choose(o,0)
            acts.append(q['action'])
            if group=='wolf':assert not m.get('attack')
        print(json.dumps(dict(seed=seed,i=i,group=group,base=acts[0],cross=acts[1])),file=f)
        if split=='test':n[seed,acts[0]=='attempt',acts[1]=='attempt']+=1
print(n)
for seed,start,end in [(211,200,324),(9896,0,52),(9897,0,44)]:
    folder=OUT/('course' if seed==211 else 'live')/str(seed)
    frames=np.load(folder/'frames.npz')['frames']
    rows=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    a=CrossHunter(vis,old)
    actions=[]
    for i in range(start//4,end//4+1):
        r=rows[i]
        t=r['tick']
        q,m=a.choose(frame(frames[i],r),t)
        actions.append((t,q['action']))
        if q['action'].startswith('wolf') or q['action'] in ('hold_track','track_pink'):
            assert not m.get('attack') and not m.get('forward')
    print(seed,actions)
    if seed==211:assert any(k=='track_pink' for _,k in actions)
    if seed==9896:assert dict(actions)[40]=='wolf_observe'
    if seed==9897:assert dict(actions)[36]=='look_again'

# Same attack boxes, without re-running the policy on a changed trajectory.
from horizon04 import skyline
import cv2,torch
for path in sorted((OUT/'course').glob('*/trace.jsonl')):
    frames=np.load(path.parent/'frames.npz')['frames']
    cut=[]
    for r in map(json.loads,path.open()):
        if r['action']!='attempt':continue
        d=r['target']
        im=frames[r['tick']//4]
        x,y,u,v=d['box']
        heat=old[0].scores(torch.from_numpy(cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)[None])).numpy()[0]
        peak=heat[max(0,int(y/4)):int(v/4)+1,max(0,int(x/4)):int(u/4)+1].max()
        if skyline(im,d) or (d['crop_prey']<.5 and peak<old[1]):cut.append(r['tick'])
    print(path.parent.name,cut)
