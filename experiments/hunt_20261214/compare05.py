"""Frozen action comparison. No tuning or learning on held-out frames."""
from safe_hunt05 import SafeHunter
from cross04 import load_legacy
from bark04 import FrozenTrunkSignal,WOOD
from validate_hunt04 import *
import torch
dest=BASE/'hunt05'
guard()
old=load_legacy()
wood=FrozenTrunkSignal(WOOD)
pre=json.loads((dest/'preflight.json').read_text())
assert not set(pre['holdout'])&(set(pre['fit'])|set(pre['valid']))
assert pre['holdout']==[9913,9943]
from pathlib import Path
for p,h in pre['hashes'].items():assert digest(Path(p))==h,p
ck=torch.load(dest/'best.pt',map_location='cpu',weights_only=False)
assert ck['epoch']==json.loads((dest/'best.json').read_text())['epoch']
def samples():
    with np.load(OUT/'9913/pairs.npz') as z:
        for i,(im,bg,k,b,red) in enumerate(zip(*[z[x] for x in ('im','bg','kind','box','red')])):
            yield '9913',i,str(k),im,0,red,b
            if not red:yield 'paired',i,'empty',bg,0,False,None
    p=OUT/'hard_v1/9943'
    for i,(im,r) in enumerate(zip(np.load(p/'empty.npz')['frames'],map(json.loads,(p/'trace.jsonl').read_text().splitlines()))):
        yield '9943',i,r['group'],im,r['pitch'],False,None
    for run in ['course_bark','course_search']:
        for p in sorted((OUT/run).glob('*/trace.jsonl')):
            frames=np.load(p.parent/'frames.npz')['frames']
            for r in map(json.loads,p.read_text().splitlines()):
                if r['action']=='attempt':
                    yield run,r['tick'],p.parent.name,frames[r['tick']//4],r['pitch'],False,None

allrows=[]
for model in ('04','05'):
    v=NewVision()
    if model=='05':v.new.model.load_state_dict(ck['state_dict'])
    totals=Counter()
    for src,i,k,im,pitch,red,b in samples():
        q,m=SafeHunter(v,old,wood).choose(dict(obs(im),location_stats=dict(pitch=pitch)),0)
        d=q.get('target')
        hit=bool(d and (b is None or b[0]<=d['cx']<b[2] and b[1]<=d['cy']<b[3]))
        attack=int(m.get('attack',0))
        allrows.append([model,src,i,k,int(red),int(hit),attack,d['kind'] if d else ''])
        group=k if src=='9913' else src
        totals[group]+=1
        totals[group+'_selected']+=int(hit)
        totals[group+'_attack']+=attack
        if red:totals['red_attack']+=attack
        if src=='9913' and hit and k==d['kind']:totals['correct']+=1
    print(model,dict(totals),flush=True)
with (dest/'compare.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','source','index','group','red','selected','attack','label'])
    w.writerows(allrows)
