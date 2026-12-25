"""Candidate for next run. Keep fix04.py immutable for the ten-map audit."""
import numpy as np
from fix04 import Hunter, wolf

def skyline(im,d):
    if d['w']*d['h']<=225:return False
    x,y,u,v=d['box']
    p=im[max(0,int(y)):int(np.ceil(v)),max(0,int(x)):int(np.ceil(u))]
    if min(p.shape[:2])<6:return False
    r,g,b=p.astype(np.int16).transpose(2,0,1)
    light=(b>=175)&(g>=125)&(b>=g-8)&(g>=r-12)
    top=light[:len(p)//3]
    return bool(light.mean()>.40 and top.mean()>.82 and
                (top.mean(axis=0)>.65).mean()>.80)

class HorizonHunter(Hunter):
    def detect(self,im):
        accepted=[]
        for d in super().detect(im):
            if not wolf(d) and skyline(im,d):
                self.rejected+=1
            else:accepted.append(d)
        return accepted

if __name__=='__main__':
    from validate_hunt04 import OUT,guard,NewVision,obs
    import json
    guard()
    removed=[]
    for path in sorted((OUT/'course').glob('*/trace.jsonl')):
        frames=np.load(path.parent/'frames.npz')['frames']
        for r in map(json.loads,path.open()):
            if r['action']=='attempt' and skyline(frames[r['tick']//4],r['target']):
                removed.append((path.parent.name,r['tick']))
    print('removed',removed)
    vis=NewVision()
    lost=total=0
    with np.load(OUT/'9913/pairs.npz') as z:
        for im in z['im']:
            raw=vis(im)
            factory=lambda _: [dict(x) for x in raw]
            old=Hunter(factory).choose(obs(im),0)[1].get('attack',0)
            new=HorizonHunter(factory).choose(obs(im),0)[1].get('attack',0)
            lost+=int(old and not new)
            total+=old
    print('9913 swings lost',lost,'of',total)
