"""Frozen 9913 comparison. No test threshold selection or model updates."""
import csv,json
from collections import Counter
import numpy as np
from active_hunt import BASE,guard,Vision,digest
from pursuit04 import NearVision,Follow,follow_step
from close_hunt import make_close_hunter
from check_active import obs
from yolo03_adapter import Yolo03Vision
OUT=BASE/'hunt04'
BEST=OUT/'best.pt'

class NewVision(NearVision):
    def __init__(self):
        assert digest(BEST)=='0f901ae662939b9b0083fc96e1aef0335f715ebf77476918d76be5fc235a2ad2'
        self.new=Yolo03Vision(BEST,use_water=True,penalty=.30)
        self.old=Vision()

def run():
    guard()
    import hashlib
    for p,h in json.loads((OUT/'preflight.json').read_text())['hashes'].items():
        assert digest(__import__('pathlib').Path(p))==h,p
    def hashes(s):
        with np.load(OUT/str(s)/'pairs.npz') as z:
            return {hashlib.sha256(im.tobytes()).hexdigest() for key in ['im','bg'] for im in z[key]}
    assert not hashes(9913)&(hashes(9910)|hashes(9911)|hashes(9912))
    with np.load(OUT/'9913/pairs.npz') as z:
        data=[]
        for i,(im,bg,k,b,red,seq) in enumerate(zip(*[z[key] for key in ['im','bg','kind','box','red','seq']])):
            data.append((i,im,str(k),b,bool(red),int(seq)))
            if not red:data.append((i,bg,'empty',[],False,int(seq)))
    out=[]
    for model,vis in [('03',NearVision()),('04',NewVision())]:
        for i,im,k,b,red,seq in data:
            det=vis(im)
            for link in (0,1):
                a=make_close_hunter(lambda _: [dict(d) for d in det])
                a.drop_search=Follow()
                if link:a.last=a.start=0;a.count=1
                r,m=follow_step(a,obs(im),4)
                d=r.get('target')
                match=bool(d and (not len(b) or b[0]<=d['cx']<b[2] and b[1]<=d['cy']<b[3]))
                out.append(dict(model=model,index=i,seq=seq,kind=k,red=int(red),link=link,match=int(match),
                      correct=int(match and d['kind']==k),swing=int(m.get('attack',0)),
                      action=r['action'],pred=d['kind'] if d else ''))
    with (OUT/'test9913.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for k in ['chicken','pig','cow','sheep','red','wolf','empty']:
        print(k,end=' ')
        for model in ('03','04'):
            for link in (0,1):
                rs=[x for x in out if x['model']==model and x['link']==link and ('red' if x['red'] else x['kind'])==k]
                print([len(rs)]+[sum(r[key] for r in rs) for key in ['match','correct','swing']],end=' ')
        print()

if __name__=='__main__':run()
