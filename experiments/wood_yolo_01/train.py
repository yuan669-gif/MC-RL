"""CPU-only supervised perception. Select checkpoint on validation maps only."""
import json,time,math,hashlib,sys,os,random
from pathlib import Path
import numpy as np, cv2
from trunk import torch,nn,TrunkYOLO,decode,STRIDES,iou,predict
from torch.nn import functional as F
P=Path(__file__).resolve().parent
BATCH=16
EPOCHS=36
STEPS=42
SEED=2319
CHECK=P/'best.pt'
torch.set_num_threads(3)
cv2.setNumThreads(1)

def inputs():
    rows=json.loads((P/'manifest.json').read_text())
    rgb=np.load(P/'frames.npy',mmap_mode='r')
    assert len(rows)==len(rgb)
    assert len(set(x['sha256'] for x in rows))==len(rows)
    owner={}
    sets={'train':[],'val':[]}
    for x,f in zip(rows,rgb):
        assert x['seed'] not in {11,23,47,83,149,211,307,401,503,607}
        assert owner.setdefault(x['seed'],x['split'])==x['split']
        if x['split'] not in sets:continue
        assert hashlib.sha256(f.tobytes()).hexdigest()==x['sha256']
        sets[x['split']].append((f,np.array(x['boxes'],dtype=np.float32).reshape(-1,4),x))
    return sets

def augment(sample):
    f,boxes,_=sample
    boxes=boxes.copy()
    if random.random()<.5:
        f=f[:,::-1]
        boxes[:,[0,2]]=128-boxes[:,[2,0]]
    # Crop by up to 25%, preserving the geometry of all visible instances.
    k=random.randint(96,128)
    x=random.randint(0,128-k);y=random.randint(0,128-k)
    f=cv2.resize(f[y:y+k,x:x+k],(128,128))
    boxes=(boxes-[x,y,x,y]).clip(0,k)*(128./k)
    boxes=boxes[(boxes[:,2]-boxes[:,0]>=3)&(boxes[:,3]-boxes[:,1]>=5)]
    if random.random()<.15:
        f=cv2.resize(cv2.resize(f,(64,64),interpolation=cv2.INTER_AREA),(128,128))
    f=f.astype(np.float32)
    f=(f-75)*random.uniform(.82,1.2)+75
    f=f*random.uniform(.75,1.25)*np.random.uniform(.94,1.06,(1,1,3))+random.uniform(-8,8)
    return f.clip(0,255).astype(np.uint8),boxes

def loss(outputs,targets):
    cells=[{},{}]
    for bi,group in enumerate(targets):
        for box in group:
            x,y,u,v=box
            s=int(u-x>=22 or v-y>=39)
            stride=STRIDES[s]
            key=(bi,int((y+v)/(2*stride)),int((x+u)/(2*stride)))
            if key not in cells[s] or (u-x)*(v-y)>cells[s][key][0]:
                cells[s][key]=((u-x)*(v-y),box)
    obj=reg=outputs[0].new_zeros(())
    for s,(raw,matched) in enumerate(zip(outputs,cells)):
        o=raw[...,4]
        bg=F.softplus(o)*o.sigmoid().square()
        obj=obj+bg.sum()
        if not matched:continue
        b,y,x=torch.tensor(list(matched)).T
        gt=torch.tensor(np.stack([a[1] for a in matched.values()]),dtype=torch.float32)
        obj=obj-bg[b,y,x].sum()+F.softplus(-o[b,y,x]).sum()
        box=decode(raw[b,y,x],s,torch.stack((x,y),1))
        reg=reg+3*(1-iou(box,gt)).sum()+.12*F.smooth_l1_loss(box/STRIDES[s],gt/STRIDES[s],reduction='sum')
    denom=max(1,sum(map(len,cells)))
    return (obj+reg)/denom

def metrics(table,threshold):
    tp=fp=n=neg=alarm=hits=pos=0
    for det,gt,meta in table:
        det=det[det[:,4]>=threshold]
        neg+=int(not len(gt));pos+=int(len(gt)>0)
        alarm+=int(not len(gt) and len(det)>0)
        n+=len(gt)
        available=gt.clone()
        matched=False
        for box in det:
            if len(available):
                vals=iou(box[:4],available)
                j=int(vals.argmax())
                if vals[j]>=.5:
                    available=torch.cat([available[:j],available[j+1:]])
                    tp+=1
                    matched=True
                    continue
            fp+=1
        hits+=int(matched)
    return dict(cut=threshold,precision=tp/max(1,tp+fp),recall=tp/max(1,n),f1=2*tp/max(1,n+tp+fp),
                frame_hits=hits,positive_frames=pos,bg_alerts=alarm,backgrounds=neg,boxes=n,tp=tp,fp=fp)

def evaluate(model,data):
    table=[]
    model.eval()
    for i in range(0,len(data),BATCH):
        pack=data[i:i+BATCH]
        det=predict(model,torch.from_numpy(np.stack([x[0] for x in pack])))
        table.extend((o,torch.from_numpy(b),m) for o,(_,b,m) in zip(det,pack))
    return table

def score(m):
    return m['f1']-.4*m['bg_alerts']/max(1,m['backgrounds'])

def main():
    random.seed(SEED);torch.manual_seed(SEED);np.random.seed(SEED)
    data=inputs()
    pos=[x for x in data['train'] if len(x[1])]
    neg=[x for x in data['train'] if not len(x[1])]
    model=TrunkYOLO()
    print('Single-class trunk YOLO / fresh weights / CPU 3 threads',flush=True)
    print('TRAIN',len(pos),'positive',len(neg),'background | VAL',len(data['val']),'| held-out test excluded',flush=True)
    print('Epochs',EPOCHS,'batches per epoch',STEPS,'batch size',BATCH,flush=True)
    def batch():
        pairs=[augment(random.choice(pos if i<11 else neg)) for i in range(BATCH)]
        return torch.from_numpy(np.stack([x[0] for x in pairs])),[x[1] for x in pairs]
    if '--check' in sys.argv:
        x,t=batch()
        with torch.no_grad():
            z=loss(model.eval()(x),t)
            assert torch.isfinite(z) and z.item()>0
        table=evaluate(model,data['val'])
        assert metrics(table,.25)['boxes']==sum(len(x[1]) for x in data['val'])
        assert metrics([(torch.tensor([[1.,1.,10.,10.,.9]]),torch.tensor([[1.,1.,10.,10.]]),{})],.3)['f1']==1.
        print('PREFLIGHT_OK',z.item())
        return
    assert '--train' in sys.argv and not CHECK.exists()
    sys.path.insert(0,str(P.parents[1]))
    from run_wood_navigation import guard
    guard()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,epochs=EPOCHS,steps_per_epoch=STEPS,pct_start=.12)
    start=time.monotonic()
    best=-100
    with (P/'metrics.jsonl').open('x',buffering=1) as log:
        for e in range(1,EPOCHS+1):
            model.train()
            history=[]
            for step in range(1,STEPS+1):
                x,t=batch()
                opt.zero_grad(set_to_none=True)
                z=loss(model(x),t)
                if not torch.isfinite(z):raise ValueError('Non-finite loss')
                z.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                schedule.step()
                history.append(z.item())
                if step in (1,14,28,42):
                    print(f'epoch {e:02}/{EPOCHS}  step {step:02}/{STEPS}  loss {np.mean(history):.4f}  elapsed {time.monotonic()-start:.1f}s',flush=True)
            table=evaluate(model,data['val'])
            val=max((metrics(table,c/100) for c in range(10,91,5)),key=score)
            native=metrics([r for r in table if r[2]['width']==128],val['cut'])
            by_map={m:metrics([r for r in table if r[2]['seed']==m],val['cut']) for m in sorted(set(r[2]['seed'] for r in table))}
            improved=score(val)>best
            if improved:
                best=score(val)
                torch.save(dict(state_dict=model.state_dict(),epoch=e,classes=['trunk'],val=val,seed=SEED,
                           manifest_sha256=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest()),P/'pending.pt')
                os.replace(P/'pending.pt',CHECK)
            print(json.dumps(dict(epoch=e,loss=float(np.mean(history)),val=val,native=native,by_map=by_map,best=improved)),file=log)
            print('VAL IoU50 P={precision:.3f} R={recall:.3f} F1={f1:.3f} cut={cut:.2f} background={bg_alerts}/{backgrounds}'.format(**val),
                  'native F1=%.3f'%native['f1'],'BEST' if improved else '',flush=True)
    print('COMPLETE',CHECK,flush=True)
if __name__=='__main__':main()
