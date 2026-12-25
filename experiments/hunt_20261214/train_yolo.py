"""Single-process, offline YOLO experiment. CAL selects both epoch and cutoff."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from hunt_probe import guard, HERE
from compare_resolution import overlaps
from tiny_yolo import TinyYolo, CLASSES, STRIDES, decode, detect, iou
from yolo_data import SceneSampler, BASE, OUT, PUBLIC, EXTRA, FIT, CAL, TEST, source, box, local, preview

SEED = 237
EPOCHS, STEPS, BATCH = 24, 80, 16
OLD = BASE/'decision_review/scores.csv'
BEST = OUT/'candidate.pt'
KEYS = CLASSES[:3]+('empty','hard')


def losses(outputs, labels):
    # Match each object to one cell. Resolve rare cell collisions by keeping
    # the larger visible instance. Empty images still supervise objectness.
    matches = [{},{}]
    for b,items in enumerate(labels):
        for x,y,u,v,k in items:
            assert 0<=x<u<=128 and 0<=y<v<=128 and 0<=k<len(CLASSES)
            s = int(max(u-x,v-y)>=20)
            key = b, (y+v)//(2*STRIDES[s]), (x+u)//(2*STRIDES[s])
            area = (u-x)*(v-y)
            if key not in matches[s] or matches[s][key][-1]<area:
                matches[s][key] = (x,y,u,v,k,area)
    terms = outputs[0].new_zeros(3)
    for s,(out,cells) in enumerate(zip(outputs,matches)):
        obj = out[...,4]
        neg = F.softplus(obj)*obj.sigmoid().square()
        zero = obj.new_zeros(())
        objloss,reg,cls = neg.sum(),zero,zero
        if cells:
            b,y,x = torch.tensor(list(cells),device=out.device).T
            gt = out.new_tensor(list(cells.values()))
            pred = out[b,y,x]
            objloss = objloss-neg[b,y,x].sum()+F.softplus(-pred[:,4]).sum()
            xyxy = decode(pred,s,torch.stack((x,y),1))
            reg = (3*(1-iou(xyxy,gt[:,:4]))).sum()+.4*F.smooth_l1_loss(
                xyxy/STRIDES[s],gt[:,:4]/STRIDES[s],reduction='sum')/4
            cls = F.cross_entropy(pred[:,5:],gt[:,4].long(),reduction='sum')
        terms = terms+torch.stack([objloss,reg,cls])
    return terms/max(1,sum(map(len,matches)))


def predict(net, data):
    net.eval()
    rows=[]
    for j in range(0,len(data),BATCH):
        chunk=data[j:j+BATCH]
        outputs=detect(net,torch.from_numpy(np.stack([item[0] for item in chunk])))
        for (_,mask,k,seed,band),det in zip(chunk,outputs):
            key=CLASSES[k] if k>=0 else ('hard' if seed>=9200 else 'empty')
            r=dict(seed=seed,band=band,key=key,score=0.,kind='',localized=False,iou=0.)
            prey=det[det[:,5]<3]
            if len(prey):
                a,b,u,v,score,kind=prey[0].tolist()
                x,y=int((a+u)/2),int((b+v)/2)
                r.update(score=score,kind=CLASSES[int(kind)],xyxy=[a,b,u,v])
                if k>=0:
                    r.update(localized=bool(overlaps(mask,x,y)),
                             iou=float(iou(prey[0,:4],torch.tensor(box(mask)))))
            rows.append(r)
    return rows


def metrics(rows,cut):
    counts,hits,box50,hard=Counter(),Counter(),Counter(),Counter()
    for r in rows:
        key=r['key']
        counts[key]+=1
        if r['score']<cut:
            continue
        if key in CLASSES:
            if r['kind']==key:
                hits[key]+=int(r['localized'])
                if 'iou' in r:
                    box50[key]+=int(r['iou']>=.5)
        else:
            hits[key]+=1
            if key=='hard':
                hard[r['band']]+=1
    rates={key:hits[key]/counts[key] for key in KEYS}
    utility=sum(rates[k] for k in CLASSES[:3])/3-1.5*rates['empty']-rates['hard']
    detail=dict(cut=cut,counts=dict(counts),hits_or_fp={k:hits[k] for k in KEYS},
                rates=rates,hard_fp_by_band=dict(hard))
    if 'iou' in rows[0]:
        detail['typed_iou50']={k:box50[k] for k in CLASSES[:3]}
        utility+=.15*sum(box50[k]/counts[k] for k in CLASSES[:3])/3
        detail['utility']=utility
    return detail


def brief(m):
    return ' '.join('%s=%d/%d'%(k,m['hits_or_fp'][k],m['counts'][k]) for k in KEYS)


def old_scores():
    rows=[]
    with OLD.open() as stream:
        for r in csv.DictReader(stream):
            if int(r['seed']) in TEST:
                rows.append(dict(seed=int(r['seed']),band=r['truth'],score=float(r['score']),
                                 kind=r['kind'],localized=r['localized']=='True',
                                 key=r['truth'] if r['group']=='labeled' else r['group']))
    return rows


def replay(net,cut):
    # Selected failures, never used for fitting, calibration or model selection.
    from PIL import Image,ImageDraw
    cases=[(5,83,[480,492,504,600]),(5,607,[596,600,608,612]),
           (4,401,[868,884,892,900]),(4,47,[912,940,968,996])]
    sheet=Image.new('RGB',(4*256,4*280),'#162130')
    draw=ImageDraw.Draw(sheet)
    rows=[]
    for i,(run,seed,ticks) in enumerate(cases):
        with np.load(BASE/f'course_hunt_{run:02d}/{seed}/frames.npz') as z:
            idx=z['ticks'].tolist()
            frames=z['frames'][[idx.index(t) for t in ticks]]
        for j,(tick,im,dets) in enumerate(zip(ticks,frames,detect(net,torch.from_numpy(frames)))):
            x,y=j*256,i*280
            sheet.paste(Image.fromarray(im).resize((256,256),Image.NEAREST),(x,y))
            draw.text((x+4,y+259),f'{seed} t={tick}',fill='white')
            rows.append(dict(run=run,seed=seed,tick=tick,detections=dets.tolist()))
            for a,b,u,v,score,k in dets.tolist():
                if score>=cut:
                    color='#ff9472' if k<3 else '#77dfff'
                    draw.rectangle((x+2*a,y+2*b,x+2*u,y+2*v),outline=color,width=2)
                    draw.text((x+2*a,y+max(0,2*b-13)),f'{CLASSES[int(k)]} {score:.2f}',fill=color)
    sheet.save(OUT/'diagnostic.png')
    return rows


def fingerprint():
    inputs=[HERE/s for s in ('train_yolo.py','yolo_data.py','tiny_yolo.py','prepare_yolo.py')]
    inputs+=[source(s) for s in FIT+CAL+TEST]+[PUBLIC,EXTRA,OLD]
    return {str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}


def check(net,sampler,rng,cal):
    print('PREVIEW',preview(sampler,SEED))
    for _ in range(32):
        images,labels=sampler.batch(rng,BATCH)
        if {b[4] for items in labels for b in items}==set(range(5)):
            break
    else:
        raise AssertionError('No five-class batch for gradient check')
    outputs=net(torch.from_numpy(images))
    assert [tuple(o.shape) for o in outputs]==[(BATCH,32,32,10),(BATCH,16,16,10)]
    loss=losses(outputs,labels)
    assert torch.isfinite(loss).all() and (loss>0).all()
    loss.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert all(float(h[-1].weight.grad.abs().sum())>0 for h in (net.small,net.large))
    assert torch.isfinite(losses(outputs,[[]]*BATCH)).all()
    # Two nearly coincident hypotheses must not turn one wolf into prey.
    fake=[torch.zeros_like(o[:1]) for o in outputs]
    for o in fake:
        o[...,4]=-20
    for j,kind,conf in [(9,3,10),(10,0,5)]:
        p=fake[0][0,10,j]
        # sigmoid(+/-log(3)) offsets both centers onto the x=10 grid line.
        p[0]=float(np.log(3))*(1 if j==9 else -1)
        p[4]=conf
        p[5+kind]=10
    d=detect(lambda _:fake,None)[0]
    assert len(d)==1 and d[0,5]==3
    stats=metrics(predict(net,cal),.45)
    print('CHECK loss',loss.tolist(),'calibration images',stats['counts'])
    print('CHECK OK - no optimizer step')



def train(net,sampler,rng,cal):
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.002,epochs=EPOCHS,steps_per_epoch=STEPS,
                                                 pct_start=.08,cycle_momentum=False)
    best=-float('inf')
    start=time.monotonic()
    for epoch in range(1,EPOCHS+1):
        guard()
        net.train()
        total=np.zeros(3)
        for step in range(1,STEPS+1):
            imgs,labels=sampler.batch(rng,BATCH)
            opt.zero_grad(set_to_none=True)
            loss=losses(net(torch.from_numpy(imgs)),labels)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total+=loss.detach().numpy()
            if step==1 or step%20==0:
                print('TRAIN epoch %02d/%d step %02d/%d obj %.3f box %.3f cls %.3f elapsed %.1fs'%(
                      epoch,EPOCHS,step,STEPS,*(total/step),time.monotonic()-start))
        rows=predict(net,cal)
        sweep=[metrics(rows,t/100) for t in range(10,91,5)]
        m=max(sweep,key=lambda r:r['utility'])
        improved=m['utility']>best
        if improved:
            best=m['utility']
            tmp=BEST.with_suffix('.tmp')
            torch.save(dict(state_dict=net.state_dict(),classes=CLASSES,cut=m['cut'],epoch=epoch,
                            calibration=m),tmp)
            tmp.replace(BEST)
        with (OUT/'history.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=epoch,loss=(total/STEPS).tolist(),selected=improved,
                                  calibration=m,sweep=sweep)),file=f)
        print('CAL %02d cut %.2f'%(epoch,m['cut']),brief(m),'BEST' if improved else '')
    saved=torch.load(BEST,map_location='cpu',weights_only=True)
    net.load_state_dict(saved['state_dict'])
    net.eval()
    print('FROZEN epoch',saved['epoch'],'cut',saved['cut'])
    rows=predict(net,list(local(TEST)))
    old=old_scores()
    def groups(a):
        return Counter((r['seed'],r['key']) for r in a)
    assert groups(rows)==groups(old)
    new_stats=metrics(rows,saved['cut'])
    old_stats=metrics(old,.45)
    print('OLD ',brief(old_stats))
    print('YOLO',brief(new_stats),'typed IoU50',new_stats['typed_iou50'])
    report=dict(epoch=saved['epoch'],calibration=saved['calibration'],old=old_stats,yolo=new_stats,
                per_seed={s:[r for r in rows if r['seed']==s] for s in TEST})
    (OUT/'validation.json').write_text(json.dumps(report,indent=2))
    (OUT/'diagnostic.json').write_text(json.dumps(replay(net,saved['cut']),indent=2))
    print('COMPLETE',OUT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train',action='store_true')
    mode.add_argument('--check',action='store_true')
    args=p.parse_args()
    guard()
    assert len(set(FIT+CAL+TEST))==len(FIT+CAL+TEST)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    sampler=SceneSampler()
    cal=list(local(CAL))
    net=TinyYolo().to(memory_format=torch.channels_last)
    config=dict(seed=SEED,epochs=EPOCHS,steps=STEPS,batch=BATCH,fit=FIT,cal=CAL,test=TEST,
                torch=str(torch.__version__),parameters=sum(p.numel() for p in net.parameters()),
                sprites=dict(zip(CLASSES,map(len,sampler.sprites))),backgrounds=len(sampler.backgrounds),
                source=json.loads((OUT/'nonprey.json').read_text())['source'],sha256=fingerprint())
    print('CPU 2 threads, single process',config['parameters'],'parameters',config['sprites'],
          config['backgrounds'],'backgrounds')
    manifest=json.dumps(config,indent=2)
    checked=OUT/'preflight.json'
    if args.check:
        check(net,sampler,rng,cal)
        checked.write_text(manifest)
    else:
        if checked.read_text()!=manifest:
            raise RuntimeError('Preflight mismatch')
        if BEST.exists() or (OUT/'history.jsonl').exists():
            raise FileExistsError('Already trained')
        with (OUT/'config.json').open('x') as f:
            f.write(manifest)
        train(net,sampler,rng,cal)


if __name__=='__main__':
    main()
