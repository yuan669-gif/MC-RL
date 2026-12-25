"""Offline serial training for the Pi 2.0 PyTorch 1.6 image and local PyTorch."""
import argparse
import json
import random
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if not hasattr(torch,'inference_mode'):
    torch.inference_mode=torch.no_grad
if not hasattr(nn,'SiLU'):
    class SiLU(nn.Module):
        def forward(self,x):return x*torch.sigmoid(x)
    nn.SiLU=SiLU
if not hasattr(torch,'minimum'):
    torch.minimum=torch.min
    torch.maximum=torch.max
import yolo02_model as animal
import trunk

P=Path(__file__).resolve().parent
CONFIG={'wood03':(28,.00033),'hunt06':(16,.00014),'close01':(42,.0012)}
META=json.loads((P/'data.json').read_text())
STRIDES=(4,8)


def network(name):
    if name=='wood03':model=trunk.TrunkYOLO()
    else:
        model=animal.TinyYolo02Aux() if name=='hunt06' else animal.TinyYolo02()
    file=P/(('hunt06' if name=='close01' else name)+'_init.npz')
    with np.load(file) as init:
        state={k:torch.from_numpy(init[k]) for k in init.files}
    if name=='close01':
        for layer in [model.small,model.large]:
            layer[-1]=nn.Conv2d(layer[-1].in_channels,12,1)
            with torch.no_grad():
                layer[-1].bias.zero_()
                layer[-1].bias[4]=-4.
        copy={k:v for k,v in state.items() if k in model.state_dict() and model.state_dict()[k].shape==v.shape}
        model.load_state_dict(copy,strict=False)
    else:model.load_state_dict(state)
    return model


def inputs(name,split):
    with np.load(P/(name+'_'+split+'.npz')) as z:
        images,labels,group=z['im'],z['gt'],z['group']
    assert len(images)==len(labels)==META['counts'][name+'_'+split]['n']
    return images,labels,group


def batch(data,ids,device,train):
    images,labels,groups=data
    x=images[ids].copy()
    b=labels[ids].astype(np.float32)
    if train:
        for i in range(len(ids)):
            valid=b[i,:,4]>=0
            if random.random()<.5:
                x[i]=x[i,:,::-1].copy()
                b[i,valid,0],b[i,valid,2]=128-b[i,valid,2],128-b[i,valid,0]
            if random.random()<.75:
                dx,dy=random.randint(-15,15),random.randint(-13,13)
                # Replicate edge pixels, never wrap an object onto the other side.
                x[i]=x[i][np.clip(np.arange(128)-dy,0,127)[:,None],np.clip(np.arange(128)-dx,0,127)]
                b[i,valid,:4]=(b[i,valid,:4]+[dx,dy,dx,dy]).clip(0,128)
    x=torch.from_numpy(x).to(device)
    if train:
        gain=.72+.54*torch.rand((len(x),1,1,1),device=device)
        tint=.95+.1*torch.rand((len(x),1,1,3),device=device)
        x=(x.float()*gain*tint).clamp(0,255)
    return x,b,groups[ids]


def loss(name,out,labels,groups):
    matched=[{},{}]
    for i,boxlist in enumerate(labels):
        for a,b,c,d,k in boxlist:
            if k<0 or min(c-a,d-b)<2:continue
            s=int((c-a>=22 or d-b>=39) if name=='wood03' else max(c-a,d-b)>=20)
            key=(i,int((b+d)/(2*STRIDES[s])),int((a+c)/(2*STRIDES[s])))
            area=(c-a)*(d-b)
            if key not in matched[s] or matched[s][key][-1]<area:
                matched[s][key]=[a,b,c,d,k,area]
    use_bg=out[0].new_tensor((groups!='partial').astype('f'))
    total=out[0].new_zeros(())
    for s,cells in enumerate(matched):
        raw=out[s]
        o=raw[...,4]
        bg=F.softplus(o)*o.sigmoid().pow(2)*use_bg[:,None,None]
        total=total+bg.sum()
        if not cells:continue
        i,y,x=torch.tensor(list(cells),device=o.device).t()
        truth=raw.new_tensor(list(cells.values()))
        target=truth[:,:4]
        pred=raw[i,y,x]
        total=total-bg[i,y,x].sum()+F.softplus(-pred[:,4]).sum()
        decoder=trunk.decode if name=='wood03' else animal.decode
        coords=decoder(pred,s,torch.stack((x,y),1).float())
        total=total+3*(1-animal.iou(coords,target)).sum()
        total=total+.1*F.smooth_l1_loss(coords/STRIDES[s],target/STRIDES[s],reduction='sum')
        if name!='wood03':
            total=total+F.cross_entropy(pred[:,5:],truth[:,4].long(),reduction='sum')
        if name=='hunt06':
            total=total+.5*F.binary_cross_entropy_with_logits(out[2+s][i,y,x,0],(truth[:,4]<4).float(),reduction='sum')
    return total/max(1,sum(map(len,matched)))


@torch.no_grad()
def validate(name,model,data,device,size):
    model.eval()
    n=0
    records=[]
    for start in range(0,len(data[0]),size):
        ids=np.arange(start,min(start+size,len(data[0])))
        x,b,groups=batch(data,ids,device,False)
        outputs=model(x)
        n+=len(ids)*float(loss(name,outputs,b,groups))
        best=[]
        for s,o in enumerate(outputs[:2]):
            grid=torch.arange(o.size(1),device=device)
            gx=grid.view(1,-1).expand(o.size(1),-1)
            decoder=trunk.decode if name=='wood03' else animal.decode
            boxes=decoder(o,s,torch.stack((gx,gx.t()),-1).float()).clamp(0,128)
            score=o[...,4].sigmoid()
            if name=='wood03':
                kind=torch.zeros_like(score)
            else:
                conf,kind=o[...,5:].softmax(-1).max(-1)
                score=score*conf
            candidate=torch.cat((boxes,score[...,None],kind.float()[...,None]),-1).reshape(len(ids),-1,6)
            best.append(candidate[torch.arange(len(ids),device=device),candidate[:,:,4].argmax(1)])
        top=torch.stack(best,1)
        chosen=top[torch.arange(len(ids),device=device),top[:,:,4].argmax(1)].cpu().numpy()
        for pred,boxes in zip(chosen,b):
            gt=boxes[boxes[:,4]>=0]
            correct=False
            if len(gt):
                inter=np.maximum(0,np.minimum(gt[:,2:4],pred[2:4])-np.maximum(gt[:,:2],pred[:2])).prod(1)
                union=(gt[:,2:4]-gt[:,:2]).prod(1)+(pred[2:4]-pred[:2]).prod()-inter
                correct=bool(np.any((gt[:,4]==pred[5])&(inter>=.5*union)))
            records.append((float(pred[4]),correct,len(gt)>0))
    scores,ok,positive=np.array(records).T
    candidates=[]
    for cut in (.15,.25,.35,.45,.55,.65,.75):
        hit=int(((scores>=cut)&(ok>0)).sum())
        alarms=int(((scores>=cut)&(positive==0)).sum())
        f1=2*hit/max(1,int(positive.sum())+int((scores>=cut).sum()))
        candidates.append((f1,cut,hit,alarms))
    f1,cut,hits,alarms=max(candidates)
    return dict(val_loss=n/len(records),top1_f1=f1,cut=cut,hits=hits,alerts=alarms,frames=len(records))


def save(path,state):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    os.replace(str(tmp),str(path))


def run(name,device,size,check):
    torch.manual_seed(58420)
    random.seed(58420)
    np.random.seed(58420)
    model=network(name).to(device)
    train=inputs(name,'train')
    val=inputs(name,'val')
    if check:
        positive=np.flatnonzero(train[1][:,0,4]>=0)
        ids=np.r_[np.arange(4),positive[np.linspace(0,len(positive)-1,44).astype(int)]]
        x,b,g=batch(train,ids,device,True)
        cost=loss(name,model(x),b,g)
        cost.backward()
        invalid=[k for k,p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert torch.isfinite(cost) and not invalid,invalid
        print('CHECK',name,float(cost),validate(name,model,tuple(z[:12] for z in val),device,8))
        return
    directory=Path('results')/name
    directory.mkdir(parents=True,exist_ok=True)
    epochs,lr=CONFIG[name]
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=lr*.08)
    print('START',name,device,len(train[0]),len(val[0]),epochs,flush=True)
    best=None
    if name!='close01':
        m=validate(name,model,val,device,size)
        print('BASELINE',name,json.dumps(m),flush=True)
        best=(m['top1_f1'],-m['val_loss'])
        save(directory/'best.pt',dict(epoch=0,state_dict=model.state_dict(),classes=META['classes'][name],val=m))
    for e in range(1,epochs+1):
        model.train()
        order=np.random.permutation(len(train[0]))
        costs=[]
        for start in range(0,len(order),size):
            ids=order[start:start+size]
            x,b,g=batch(train,ids,device,True)
            optimizer.zero_grad()
            cost=loss(name,model(x),b,g)
            cost.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),10.)
            if not torch.isfinite(cost) or not np.isfinite(float(norm)):raise RuntimeError('nonfinite loss/gradient')
            optimizer.step()
            costs.append(float(cost))
            if start==0 or (start//size+1)%40==0:
                print('TRAIN',name,'epoch',e,'/',epochs,'batch',start//size+1,'loss',round(costs[-1],4),flush=True)
        schedule.step()
        m=validate(name,model,val,device,size)
        if not np.isfinite(m['val_loss']):raise RuntimeError('nonfinite validation loss')
        entry=dict(epoch=e,train_loss=float(np.mean(costs)),**m)
        print('VAL',name,json.dumps(entry),flush=True)
        with (directory/'metrics.jsonl').open('a') as log:print(json.dumps(entry),file=log)
        ck=dict(state_dict=model.state_dict(),epoch=e,classes=META['classes'][name],val=m)
        rank=(m['top1_f1'],-m['val_loss'])
        if best is None or rank>best:
            save(directory/'best.pt',ck)
            best=rank
        save(directory/'last.pt',ck)
    print('DONE',name,'best validation top1 F1',best[0],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    device='cpu' if args.check or args.cpu else 'cuda'
    print('PyTorch',torch.__version__,device,flush=True)
    if device=='cuda':
        assert torch.cuda.is_available() and os.environ.get('SLURM_JOB_PARTITION')=='dgx2'
        print('GPU',torch.cuda.get_device_name(0),flush=True)
    for name in ('wood03','hunt06','close01'):
        run(name,device,24 if device=='cpu' else 64,args.check)
