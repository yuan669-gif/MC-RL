"""CPU-only offline fine-tune from close01. Input labels are never policy inputs."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/'pi2_batch01'))
import train_serial as tr

SOURCE = BASE/'aliyun_a10/run01/results/close01/best.pt'
SHA = '56e3676e016ffaa28fe1b0e615a22381d97dae1360d8095b04caa62f43e6961b'
TASK = 'close01'
EPOCHS, STEPS = 10, 50
SEED = 58432
CLASSES = tr.META['classes'][TASK]
digest = lambda x: hashlib.sha256(x.tobytes()).hexdigest()

def inputs():
    train = tr.inputs(TASK, 'train')
    val = tr.inputs(TASK, 'val')
    seen = {digest(im) for im in train[0]}
    val_sha = {digest(im) for im in val[0]}
    assert not seen & val_sha
    extra, rows, boxes = [], [], []
    for stem in ('course_optional','regions_optional'):
        meta = json.loads((BASE/(stem+'.json')).read_text())
        with np.load(BASE/(stem+'.npz')) as z:
            assert len(z['im']) == len(meta)
            for m,im,k,box in zip(meta,z['im'],z['kind'],z['box']):
                if k not in ('pumpkin','lava'):
                    continue
                assert m['kind']==k and box.tolist()==m['box']
                assert m['seed']=={'pumpkin':47, 'lava':307}[k]
                assert im.shape==(128,128,3) and im.dtype==np.uint8
                assert digest(im)==m['sha256'] and m['sha256'] not in seen | val_sha
                seen.add(m['sha256'])
                a,b,c,d=m['box']
                assert 0<=a<c<=128 and 0<=b<d<=128
                rows.append(dict(m,split='train_course_region'))
                extra.append(im)
                boxes.append([a,b,c,d,CLASSES.index(k)])
    assert len(rows)==23 and sum(m['kind']=='lava' for m in rows)==8
    assert len(train[0])==4024 and len(val[0])==709
    # Preserve the controlled validation split. A second view stresses resolution
    # and contrast without adding new independent samples.
    degraded = np.stack([cv2.resize(cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA),
                         (128,128),interpolation=cv2.INTER_NEAREST) for x in val[0]])
    stress = ((degraded.astype('f')*.83).astype('uint8'),val[1],val[2])
    return train,val,stress,(np.stack(extra),np.array(boxes,dtype='f')),rows

def course_batch(data,rng):
    frames,labels=data
    ids=np.concatenate([rng.choice(np.flatnonzero(labels[:,4]==k),2,replace=False) for k in (0,1)])
    result=[]
    y=labels[ids].copy()
    for j,i in enumerate(ids):
        x=frames[i]
        a,b,c,d=y[j,:4]
        if rng.random()<.5:
            x=x[:,::-1]
            a,c=128-c,128-a
        scale=min(rng.uniform(.80,1.23),128/max(c-a,d-b))
        dx=np.clip(rng.uniform(-16,16)+64*(1-scale),-a*scale,128-c*scale)
        dy=np.clip(rng.uniform(-12,12)+64*(1-scale),-b*scale,128-d*scale)
        mat=np.array([[scale,0,dx],[0,scale,dy]],dtype='f')
        im=cv2.warpAffine(x,mat,(128,128),borderMode=cv2.BORDER_REPLICATE)
        y[j,:4]=(np.array([a,b,c,d])*scale+[dx,dy,dx,dy]).clip(0,128)
        result.append(im)
    x=torch.from_numpy(np.stack(result)).float()
    x=(x*(.78+.42*torch.rand(len(y),1,1,1))*(.97+.06*torch.rand(len(y),1,1,3))).clamp(0,255)
    return x,y[:,None,:]

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    print('Checking close01 checkpoint and source labels...',flush=True)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA
    ck=torch.load(SOURCE,map_location='cpu',weights_only=True)
    assert ck['classes']==CLASSES and ck['epoch']==29
    model=tr.network(TASK)
    model.load_state_dict(ck['state_dict'],strict=True)
    for mod in [model.shallow,model.middle,model.deep]:
        mod.requires_grad_(False)
    train,val,stress,extra,rows=inputs()
    assert train[1].shape[1:]==(1,5)
    print('PREFLIGHT OK | CPU, 4 threads | base 4024 + 8 lava + 15 pumpkin | validation 709')
    if '--check' in sys.argv:
        xx,yy=course_batch(extra,rng)
        with torch.no_grad():
            assert torch.isfinite(tr.loss(TASK,model.eval()(xx),yy,np.array(['partial']*4)))
        print('CHECK OK')
        return
    dest=HERE/'run01'
    dest.mkdir(exist_ok=False)
    meta=dict(source_sha256=SHA,classes=CLASSES,seed=SEED,epochs=EPOCHS,steps_per_epoch=STEPS,
              original_maps=[*range(58420,58427),9940,9941],course_maps=[47,307],
              validation_maps=[58427,9942],held_out=[58428,58429,9943],course_rows=rows,
              batch=dict(original_positive=17,background=3,course_lava=2,course_pumpkin=2))
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2))
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.00016,weight_decay=.0005)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS,eta_min=.000018)
    pos=np.flatnonzero(train[1][:,0,4]>=0)
    neg=np.flatnonzero(train[1][:,0,4]<0)
    assert len(pos)==3640 and len(neg)==384
    start=time.monotonic()
    best=None
    tuned=None
    for e in range(EPOCHS+1):
        losses=[]
        if e:
            model.train()
            for m in model.modules():
                if isinstance(m,torch.nn.BatchNorm2d):m.eval()
            for step in range(1,STEPS+1):
                ids=np.r_[rng.choice(pos,17,replace=False),rng.choice(neg,3,replace=False)]
                x,b,g=tr.batch(train,ids,'cpu',True)
                x2,b2=course_batch(extra,rng)
                # Only the annotated regions are supervised on the course images.
                # The other 20 frames per batch supervise background suppression.
                optim.zero_grad(set_to_none=True)
                z=model(torch.cat([x,x2]))
                loss=tr.loss(TASK,z,np.concatenate((b,b2)),np.concatenate((g,['partial']*4)))
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                if not (torch.isfinite(loss) and torch.isfinite(norm)):raise ValueError('non-finite gradient')
                optim.step()
                losses.append(float(loss))
                if step==1 or step%10==0:
                    print('TRAIN close02 epoch %d/%d batch %d/%d mean_loss %.4f elapsed %.1fs' %
                          (e,EPOCHS,step,STEPS,np.mean(losses),time.monotonic()-start),flush=True)
            decay.step()
        main_val=tr.validate(TASK,model,val,'cpu',32)
        low=tr.validate(TASK,model,stress,'cpu',32)
        if not np.isfinite(main_val['val_loss']+low['val_loss']):raise ValueError('invalid validation loss')
        if e==0:
            assert abs(main_val['top1_f1']-ck['val']['top1_f1'])<1e-6
            base=main_val
        eligible=(main_val['hits']>=base['hits']-5 and main_val['alerts']<=base['alerts']+2)
        rank=(main_val['top1_f1']+low['top1_f1'],-main_val['val_loss']-low['val_loss'])
        entry=dict(epoch=e,val=main_val,low_res=low,eligible=eligible,
                   train_loss=float(np.mean(losses)) if e else None)
        record=dict(epoch=e,classes=CLASSES,state_dict=model.state_dict(),val=main_val,
                    low_res=low,source_sha256=SHA,course_maps=[47,307])
        tr.save(dest/'last.pt',record)
        if e and (tuned is None or (eligible,rank)>tuned):
            tuned=(eligible,rank)
            tr.save(dest/'best_tuned.pt',record)
        if eligible and (best is None or rank>best):
            best=rank
            best_e=e
            tr.save(dest/'best.pt',record)
        entry.update(best_epoch=best_e)
        with (dest/'metrics.jsonl').open('a') as f:print(json.dumps(entry),file=f)
        print('VAL epoch %d | F1 %.4f | low-res F1 %.4f | background %d/192 | best %d' %
              (e,main_val['top1_f1'],low['top1_f1'],main_val['alerts'],best_e),flush=True)
    print('DONE close02 | best epoch',best_e,'| 0 means original checkpoint retained',flush=True)

if __name__=='__main__':main()
