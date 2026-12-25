"""Mine empty-map proposals, score old vision signals on the same boxes."""
import json,hashlib,cv2,torch,numpy as np
from fix04 import Hunter,NewVision
from horizon04 import skyline
from validate_hunt04 import guard,obs,OUT
from collect_hard04 import ROOT,SPLIT
from hunt_probe import load_models
from collections import Counter

def inputs():
    for seed,split in SPLIT.items():
        p=ROOT/str(seed)
        meta=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
        frames=np.load(p/'empty.npz')['frames']
        assert len(meta)==len(frames)==192
        for i,(m,im) in enumerate(zip(meta,frames)):
            yield seed,i,split,m['group'],im,m['pitch'],False
    for seed,split in [(9912,'cal'),(9913,'test')]:
        with np.load(OUT/str(seed)/'pairs.npz') as z:
            for i,(im,k,red) in enumerate(zip(z['im'],z['kind'],z['red'])):
                yield seed,i,split,str(k),im,0.,bool(red)

def main():
    guard()
    vis=NewVision()
    old,threshold,_,_=load_models()
    print('threshold',threshold)
    bank=set()
    hits=Counter()
    with (ROOT/'scores.jsonl').open('w') as f:
        for seed,i,split,group,im,pitch,red in inputs():
            key=hashlib.sha256(im.tobytes()).hexdigest()
            if key in bank:continue
            bank.add(key)
            det=vis(im)
            q,m=Hunter(lambda _:det).choose(dict(obs(im),location_stats=dict(pitch=pitch)),0)
            d=q.get('target')
            row=dict(seed=seed,i=i,split=split,group=group,red=red,sha=key,action=q['action'],target=d)
            if d:
                hits[seed,group]+=1
                x,y,u,v=d['box']
                heat=old.scores(torch.from_numpy(cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)[None])).numpy()[0]
                region=heat[max(0,int(y/4)):int(v/4)+1,max(0,int(x/4)):int(u/4)+1]
                match=max([b['score'] for b in vis.old(im) if x<=b['cx']<=u and y<=b['cy']<=v and b['wolf']<.5]+[0])
                row.update(heat=float(region.max()),legacy=match,crop=d['crop_prey'],sky=skyline(im,d))
            print(json.dumps(row),file=f)
    print(len(bank),hits)

if __name__=='__main__':main()
