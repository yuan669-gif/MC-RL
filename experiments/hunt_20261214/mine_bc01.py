"""Mining BC. Standard 64x64 RGB + course vector, one decision per four ticks."""
import json,sys,time,math
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'upstream'))
DATA=HERE/'native_128'
OUT=DATA/'mine_bc01'
ACTIONS=['chop','walk','wait','hold','surface','equip_pickaxe','craft_torch','place_torch',
         'pitch+','pitch-','yaw+','yaw-']
def label(name):
    if name in ('settle','recheck'):name='wait'
    for axis in ('pitch','yaw'):
        if name.startswith(axis):
            n=int(name[len(axis):])
            assert abs(n) in (5,10,15,20,25,30)
            return ACTIONS.index(axis+('+' if n>0 else '-')),abs(n)//5-1
    return ACTIONS.index(name),-100

def decode(k,mag):
    name=ACTIONS[k]
    if k>=8:
        camera=np.zeros(2,np.float32)
        camera[int(name.startswith('yaw'))]=(mag+1)*5*(1 if name.endswith('+') else -1)/4
        return dict(camera=camera)
    return [dict(attack=1),dict(forward=1),{},dict(sneak=1),dict(forward=1,jump=1),
            dict(equip='wooden_pickaxe'),dict(craft='torch'),dict(place='torch')][k]

def read(seed):
    d=DATA/('route10' if seed<=76033 else 'mine_collect04')/str(seed)
    r=json.loads((d/'result.json').read_text())
    assert r['seed']==seed and r['fixture']==['wooden_pickaxe','stick']
    if 'placed' not in r['marks']:return None
    with np.load(d/'demo.npz',allow_pickle=False) as f:
        assert set(f.files)=={'pov','state','action'}
        im,v,a=f['pov'],f['state'],f['action'].tolist()
    n=len(a)
    assert im.shape==(n,64,64,3) and im.dtype==np.uint8
    assert v.shape==(n,67) and np.isfinite(v).all()
    assert Counter(a)==r['actions'] and 4*n==r['ticks']==r['marks']['placed']
    assert a[-1]=='place_torch' and 'craft_torch' in a and 'coal' in r['marks']
    return im,v,np.array([label(x) for x in a],dtype=np.int64)

if __name__=='__main__' and '--audit-old' in sys.argv:
    for seed in range(76031,76034):print(seed,len(read(seed)[0]))
    sys.exit()

import torch
from torch import nn
from torch.nn import functional as F
from mc_rl.models import PovEncoder
from survive_day.constants import EVAL_SEEDS

class MiningBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb=PovEncoder(96)
        self.vec=nn.Sequential(nn.Linear(67,64),nn.ReLU())
        self.gru=nn.GRU(160,128,batch_first=True)
        self.policy=nn.Linear(128,len(ACTIONS))
        self.angle=nn.Linear(128,6)
    def forward(self,im,v,h=None):
        rgb=self.rgb(im.flatten(0,1)).reshape(*v.shape[:2],96)
        y,h=self.gru(torch.cat([rgb,self.vec(v)],-1),h)
        return self.policy(y),self.angle(y),h

def metrics(y,p,m):
    ok=p==y[:,0]
    exact=ok & ((y[:,1]<0)|(m==y[:,1]))
    rec={name:float(ok[y[:,0]==k].float().mean()) for k,name in enumerate(ACTIONS) if (y[:,0]==k).any()}
    return dict(exact=float(exact.float().mean()),accuracy=float(ok.float().mean()),
                macro=sum(rec.values())/len(rec),recall=rec)

@torch.no_grad()
def evaluate(model,db,seeds):
    model.eval()
    result={}
    for seed in seeds:
        im,v,y=db[seed]
        logits,mag,_=model(im[None],v[None])
        result[seed]=metrics(y,logits[0].argmax(-1),mag[0].argmax(-1))
    return result

def train():
    torch.manual_seed(492)
    torch.set_num_threads(3)
    rng=np.random.default_rng(492)
    seeds=list(range(76031,76039))
    assert not set(seeds)&set(EVAL_SEEDS)
    db={}
    for s in seeds:
        data=read(s)
        if data is not None:db[s]=tuple(torch.from_numpy(x) for x in data)
    val=[76033]
    fresh=[s for s in db if s>76033]
    if len(fresh)>=2:val.append(fresh[-1])
    tr=[s for s in db if s not in val]
    assert set(tr).isdisjoint(val) and len(tr)>=2
    config=dict(train=tr,val=val,excluded=[s for s in seeds if s not in db],
                lengths={s:len(db[s][0]) for s in db},actions=ACTIONS,repeat=4)
    OUT.mkdir(exist_ok=False)
    (OUT/'split.json').write_text(json.dumps(config,indent=2))
    print('SPLIT',config,flush=True)
    freq=torch.bincount(torch.cat([db[s][2][:,0] for s in tr]),minlength=len(ACTIONS))
    weight=(freq.max()/freq.clamp_min(1)).float().pow(.52).clamp_max(22)
    model=MiningBC()
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    epochs=36
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    best=-1
    print('TRAIN_START',epochs,'epochs | CPU | counts',freq.tolist(),flush=True)
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        # Shuffle contiguous blocks within maps. Carry eight warm-up frames.
        blocks=[(s,i) for s in tr for i in range(0,len(db[s][0]),32)]
        rng.shuffle(blocks)
        for j in range(0,len(blocks),6):
            batch=blocks[j:j+6]
            parts=[]
            for s,i in batch:
                idx=torch.arange(i-8,i+32)
                n=len(db[s][0])
                im,v,y=[x[idx.clamp(0,n-1)] for x in db[s]]
                parts.append((im,v,y,(idx>=i)&(idx<n)))
            im,v,y,mask=[torch.stack(z) for z in zip(*parts)]
            logits,mag,_=model(im,v)
            y=y[mask]
            loss=F.cross_entropy(logits[mask],y[:,0],weight=weight)
            if (y[:,1]>=0).any():loss=loss+.45*F.cross_entropy(mag[mask],y[:,1])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.item())
        sched.step()
        scores=evaluate(model,db,val)
        macro=np.mean([r['macro'] for r in scores.values()])
        exact=np.mean([r['exact'] for r in scores.values()])
        score=float(.65*macro+.35*exact)
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val=scores,score=score)
        with (OUT/'metrics.jsonl').open('a') as f:print(json.dumps(record),file=f)
        if score>best:
            best=score
            torch.save(dict(model=model.state_dict(),config=config,metrics=record),OUT/'best.pt')
        print('Epoch %02d/%d  loss %.4f  val exact %.1f%%  macro recall %.1f%%  best %.4f'%
              (epoch,epochs,record['loss'],100*exact,100*macro,best),flush=True)
    torch.save(dict(model=model.state_dict(),config=config,metrics=record),OUT/'last.pt')
    print('DONE',OUT,flush=True)

if __name__=='__main__':train()
