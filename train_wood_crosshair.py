"""Train an RGB-only crosshair-log candidate from audited pre-action ray labels.
No expert action or privileged state enters the network. No auto deployment.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')

class CrosshairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(32*8*8,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,pov):
        # Center crop is identical in training and future inference.
        x=pov[:,16:48,16:48].permute(0,3,1,2).float()/255
        return self.net(x).squeeze(-1)

def targets(rows):
    return np.array([int(bool((ray:=r['provenance']['ray']) and ray['hit']=='block' and ray['type']=='log' and ray['distance']<=4)) for r in rows],np.float32)

def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)

def main(source,out,extra_source=None):
    torch.set_num_threads(1);torch.manual_seed(913);rng=np.random.default_rng(913)
    out.mkdir(parents=True,exist_ok=False)
    assert (source/'complete.json').exists(),'Data collection must finish first'
    manifest=json.loads((source/'manifest.json').read_text());assert manifest['seeds']==list(range(33410,33418))
    if extra_source is not None:
        assert (extra_source/'complete.json').exists()
        extra_manifest=json.loads((extra_source/'manifest.json').read_text())
        assert extra_manifest['seeds']==list(range(33420,33428))
    def load(seeds,root):
        frames=[];ys=[];counts=[]
        for seed in seeds:
            folder=root/str(seed);rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
            with np.load(folder/'student.npz') as d:pov=d['pov'].copy()
            y=targets(rows);assert len(y)==len(pov)
            frames.append(pov);ys.append(y);counts.append(dict(seed=seed,samples=len(y),positive=int(y.sum()),source=str(root)))
        return torch.from_numpy(np.concatenate(frames)),torch.from_numpy(np.concatenate(ys)),counts
    tr,y,tc=load(range(33410,33416),source);dev,dy,dc=load((33416,33417),source)
    if extra_source is not None:
        tx,ty,te=load(range(33420,33424),extra_source);dx,dyy,de=load(range(33424,33428),extra_source)
        tr=torch.cat([tr,tx]);y=torch.cat([y,ty]);tc+=te
        dev=torch.cat([dev,dx]);dy=torch.cat([dy,dyy]);dc+=de
    config=dict(train=tc,development=dc,seed=913,epochs=30,lr=.0003,threshold=.9,
        input='RGB center 32x32 only',target='pre-action ray is log within 4 blocks',
        precision_floor=.9,recall_floor=.5,minimum_predicted_positives=10,
        note='Development map split, not final holdout. Additional cohort uses more expert-guided execution. All original hard maps are retained. Positive labels describe crosshair/reach, not every visible tree. No policy/survival update.')
    write(out/'config.json',config)
    if y.sum()<20 or dy.sum()<10 or (1-y).sum()<20 or (1-dy).sum()<10:
        write(out/'complete.json',dict(accepted_offline=False,reason='insufficient positive/negative audited samples',game_tested=False))
        print('CROSSHAIR_DATA_INSUFFICIENT',flush=True);return
    model=CrosshairNet();opt=torch.optim.Adam(model.parameters(),lr=.0003)
    best=float('inf');stale=0;hist=[];selected=None
    for epoch in range(1,31):
        model.train();order=rng.permutation(len(y))
        for i in range(0,len(y),64):
            ids=order[i:i+64];images=tr[ids].clone()
            # Left/right reflection preserves a centered crosshair target.
            flip=rng.random(len(ids))<.5;images[flip]=images[flip].flip(2)
            logits=model(images);loss=F.binary_cross_entropy_with_logits(logits,y[ids])
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with torch.no_grad():
            p=torch.cat([model(dev[i:i+128]).sigmoid() for i in range(0,len(dy),128)])
            brier=float(((p-dy)**2).mean());pred=p>=.9
            tp=int(((dy==1)&pred).sum());n=int(pred.sum());positive=int(dy.sum())
            row=dict(epoch=epoch,brier=brier,precision=tp/n if n else 0.,recall=tp/positive,predicted_positives=n)
            cursor=0;row['per_map']=[]
            for record in dc:
                end=cursor+record['samples'];mp=pred[cursor:end];my=dy[cursor:end]
                mtp=int(((my==1)&mp).sum());mn=int(mp.sum());myp=int(my.sum())
                row['per_map'].append(dict(seed=record['seed'],positive=myp,predicted_positive=mn,
                    precision=mtp/mn if mn else None,recall=mtp/myp if myp else None,false_positive=mn-mtp))
                cursor=end
            assert cursor==len(dy)
        if brier<best-1e-5:
            best=brier;stale=0;selected=row
            torch.save(dict(state_dict=model.state_dict(),metrics=row,config=config),out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        else:stale+=1
        hist.append(row);write(out/'history.json',hist);print('CROSSHAIR_EPOCH',json.dumps(row),flush=True)
        if stale>=6:break
    accepted=selected['precision']>=.9 and selected['recall']>=.5 and selected['predicted_positives']>=10
    write(out/'complete.json',dict(accepted_offline=accepted,selected_metrics=selected,epochs=len(hist),
                                  game_tested=False,submission_promoted=False))
    print('CROSSHAIR_TRAINING_COMPLETE',accepted,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--extra-source',type=Path);a=p.parse_args();main(a.source,a.out,a.extra_source)
