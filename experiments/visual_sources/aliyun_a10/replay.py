"""Same single-frame action test as compare05 with no changes to the controller."""
import csv, sys, json
from pathlib import Path
import numpy as np
import torch

out=Path(__file__).resolve().parent/'run01'
h=out.parents[2]/'hunt_20261214'
sys.path.insert(0,str(h))
from safe_hunt05 import SafeHunter
from cross04 import load_legacy
from bark04 import FrozenTrunkSignal, WOOD
from validate_hunt04 import guard, NewVision, OUT, obs

def samples():
    with np.load(OUT/'9913/pairs.npz') as z:
        for i,(im,bg,k,b,r) in enumerate(zip(*(z[key] for key in ['im','bg','kind','box','red']))):
            yield '9913',i,str(k),im,0,r,b
            if not r:yield 'paired',i,'empty',bg,0,False,None
    p=OUT/'hard_v1/9943'
    for i,(im,r) in enumerate(zip(np.load(p/'empty.npz')['frames'],map(json.loads,(p/'trace.jsonl').read_text().splitlines()))):
        yield '9943',i,r['group'],im,r['pitch'],False,None
    for run in ['course_bark','course_search']:
        for f in sorted((OUT/run).glob('*/trace.jsonl')):
            frames=np.load(f.parent/'frames.npz')['frames']
            for r in map(json.loads,f.read_text().splitlines()):
                if r['action']=='attempt':
                    yield run,r['tick'],f.parent.name,frames[r['tick']//4],r['pitch'],False,None

guard()
legacy=load_legacy()
wood=FrozenTrunkSignal(WOOD)
vision=NewVision()
examples=list(samples())
with (out/'actions.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','source','index','group','red','selected','attack','label'])
    for tag,path in [('05',OUT.parent/'hunt05/best.pt'),('06',out/'results/hunt06/best.pt')]:
        state=torch.load(path,map_location='cpu',weights_only=True)['state_dict']
        vision.new.model.load_state_dict(state,strict=True)
        vision.new.model.eval()
        for src,i,k,im,pitch,red,b in examples:
            q,m=SafeHunter(vision,legacy,wood).choose(dict(obs(im),location_stats=dict(pitch=pitch)),0)
            d=q.get('target')
            hit=bool(d and (b is None or b[0]<=d['cx']<b[2] and b[1]<=d['cy']<b[3]))
            writer.writerow([tag,src,i,k,int(red),int(hit),int(m.get('attack',0)),d['kind'] if d else ''])
        print(tag,len(examples),flush=True)
