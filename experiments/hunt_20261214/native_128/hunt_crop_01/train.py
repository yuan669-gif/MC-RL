"""Offline crop verifier. Only RGB enters the two networks."""
from pathlib import Path
import sys, json, hashlib, math
from collections import Counter,defaultdict
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from collect import SPLIT,OUT,KINDS,guard
BASE=OUT.parent
sys.path.insert(0,str(BASE/'yolo_02_prep'))
from yolo02_model import TinyYolo02Aux,candidate_batch,CLASSES
WEIGHT=BASE/'yolo_02/B/B_final.pt'
YOLO_SHA='42b4aad1eb1f78442c70a8f15a1fcf35ea2731aa11b89bec068529699e581830'
FIX=BASE/'yolo_02_prep/local_yolo02_fixed'
SEED=3181

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def frozen():
    assert digest(WEIGHT)==YOLO_SHA
    net=TinyYolo02Aux()
    net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=False)['state_dict'])
    return net.requires_grad_(False).eval().to(memory_format=torch.channels_last)

def box(mask):
    y,x=np.where(mask)
    assert len(x)>0
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]

def crop(rgb,b,rng=None):
    # Preserve aspect ratio. Give the verifier a margin around the detector box.
    x,y,u,v=b
    cx,cy=(x+u)/2,(y+v)/2
    size=max(8,max(u-x,v-y)*1.24)
    if rng is not None:
        cx,cy=np.array([cx,cy])+rng.uniform(-.07,.07,2)*size
        size*=rng.uniform(.90,1.13)
    scale=40/size
    mat=np.float32([[scale,0,19.5-scale*(cx-.5)],[0,scale,19.5-scale*(cy-.5)]])
    out=cv2.warpAffine(rgb,mat,(40,40),borderMode=cv2.BORDER_REPLICATE)
    if rng is not None:
        if rng.random()<.5:out=out[:,::-1]
        out=cv2.convertScaleAbs(out,alpha=rng.uniform(.76,1.21),beta=rng.uniform(-6,6))
    return out

class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        d=3
        for c in (20,32,48):
            layers.extend([nn.Conv2d(d,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.SiLU(),
                           nn.Conv2d(c,c,3,2,1,bias=False),nn.BatchNorm2d(c),nn.SiLU()])
            d=c
        self.layers=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.2),nn.Linear(192,6))
    def forward(self,x):
        return self.layers(x.permute(0,3,1,2).float()/127.5-1)

def read(seed):
    with np.load(OUT/str(seed)/'pairs.npz') as z:
        assert int(z['seed'])==seed and str(z['split'])==SPLIT[seed]
        data=[]
        seen=set()
        for im,m,k,i,t in zip(z['pov'],z['mask'],z['species'],z['pose'],z['ticks']):
            assert im.dtype==np.uint8 and im.shape==(128,128,3)
            sig=hashlib.sha256(im).hexdigest()
            if sig in seen:continue
            seen.add(sig)
            data.append((im,box(m),CLASSES.index(str(k)),f'{seed}_{k}_{i}',int(t)))
        return data,z['background'].copy()

def sources():
    files=[WEIGHT,OUT/'collect.py',OUT/'train.py']+[OUT/str(s)/'pairs.npz' for s in SPLIT]
    files.extend(FIX/f'{s}.npz' for s in [9410,9411])
    return {str(p.relative_to(BASE)):digest(p) for p in files}

def audit():
    from PIL import Image,ImageDraw
    seen={}
    stats={}
    for seed,split in SPLIT.items():
        data,_=read(seed)
        groups=defaultdict(list)
        for im,b,k,g,t in data:
            sig=hashlib.sha256(im).hexdigest()
            assert seen.setdefault(sig,split)==split
            groups[g].append((im,b,k,t))
        counts=Counter(CLASSES[r[2]] for r in data)
        nseq=Counter(CLASSES[r[0][2]] for r in groups.values())
        print(seed,split,dict(counts),dict(nseq))
        stats[seed]=dict(split=split,unique=dict(counts),sequences=dict(nseq))
        sheet=Image.new('RGB',(12*74,4*102),'#1d2530')
        pen=ImageDraw.Draw(sheet)
        for j,k in enumerate(KINDS):
            for i in range(12):
                a=groups.get(f'{seed}_{k}_{i}')
                if not a:continue
                im,b,_,t=a[len(a)//2]
                x,y=i*74,j*102
                sheet.paste(Image.fromarray(crop(im,b)).resize((72,72),Image.NEAREST),(x,y))
                pen.text((x,y+73),k,fill='white')
                pen.text((x,y+85),str(i)+' t'+str(t),fill='white')
        sheet.save(OUT/f'qa_{seed}.png')
        assert all(nseq[k]>=2 for k in KINDS)
    return stats

def pools():
    # Stratify by species, then map and clip. Legacy frames are train-only.
    p=[defaultdict(lambda:defaultdict(list)) for _ in CLASSES]
    for s in [9410,9411]:
        with np.load(FIX/f'{s}.npz') as z:
            rgb=z['pov']; seq=z['frame_sequence']
            for i,k,m,b in zip(z['object_frame'],z['object_species'],z['object_mask'],z['object_box']):
                assert np.array_equal(box(m),b)
                p[CLASSES.index(str(k))][s][seq[i]].append((rgb[i],b.tolist()))
    for s,split in SPLIT.items():
        if split!='train':continue
        for im,b,k,g,t in read(s)[0]:
            p[k][s][g].append((im,b))
    return [[list(groups.values()) for groups in bymap.values()] for bymap in p]

def batch(pool,rng,n=32):
    def pick(xs):
        return xs[int(rng.integers(len(xs)))]
    ks=rng.choice(6,n,p=[.12,.16,.18,.19,.25,.10])
    ims=[crop(*pick(pick(pick(pool[k]))),rng=rng) for k in ks]
    return torch.from_numpy(np.stack(ims)),torch.tensor(ks,dtype=torch.long)

def loss(net,x,y):
    z=net(x)
    # Extra supervision for prey versus wolf/other, using shared class logits.
    binary=torch.stack((z[:,4:].logsumexp(1),z[:,:4].logsumexp(1)),dim=1)
    return F.cross_entropy(z,y)+.45*F.cross_entropy(binary,(y<4).long())

@torch.inference_mode()
def proposals(yolo,images):
    allrows=[]
    for j in range(0,len(images),32):
        x=torch.from_numpy(np.stack(images[j:j+32]))
        for det in candidate_batch(yolo,x,mode='objectness'):
            # Same candidate list for both policies. Reject only, never add targets.
            rows=[]
            for d in det.tolist():
                if d[4]<.25:continue
                search=d[4]>=.45 and d[5]/d[4]>=.57 and np.argmax(d[6:12])<4
                rows.append(dict(box=d[:4],obj=d[4],aux=d[5]/d[4],search=search,
                                 original=search and d[5]/d[4]>=.95))
            allrows.append(rows)
    return allrows

def dataset(yolo,split):
    data=[]
    for seed,part in SPLIT.items():
        if split!=part:continue
        a,bg=read(seed)
        data+=a+[(im,None,6,f'{seed}_empty_{i}',0) for i,im in enumerate(bg)]
    candidates=proposals(yolo,[r[0] for r in data])
    samples=[]; meta=[]
    for (im,b,k,g,t),dets in zip(data,candidates):
        ids=[]
        for d in dets:
            x,y,u,v=d['box']
            if b is None or b[0]<=(x+u)/2<b[2] and b[1]<=(y+v)/2<b[3]:
                ids.append((len(samples),d['original'],d['search']))
                samples.append(crop(im,d['box']))
        ref=None
        if b is not None:
            ref=len(samples)
            samples.append(crop(im,b))
        meta.append((k,g,t,ids,ref))
    return meta,torch.from_numpy(np.stack(samples)) if samples else None

@torch.inference_mode()
def score(net,data):
    meta,images=data
    net.eval()
    pr=[] if images is None else torch.cat([net(z).softmax(1)[:,:4].sum(1) for z in images.split(64)]).tolist()
    return [dict(kind=k,seq=g,tick=t,base=any(old for i,old,s in ids),
                 score=max([pr[i] for i,old,s in ids if old] or [-1]),
                 loose=max([pr[i] for i,old,s in ids if s] or [-1]),
                 raw=max([pr[i] for i,old,s in ids] or [-1]),
                 reference=pr[ref] if ref is not None else -1) for k,g,t,ids,ref in meta]

def metrics(rows,mode,cut):
    stats=[]
    for k in range(7):
        a=[r for r in rows if r['kind']==k]
        ok=[r for r in a if r[mode]>=cut]
        stats.append(dict(pass_n=len(ok),n=len(a),pass_seq=len({r['seq'] for r in ok}),seq=len({r['seq'] for r in a})))
    return stats

def rank(st):
    # Compare rates per species and sequence, avoiding credit for rejecting everything.
    frac=lambda x:x['pass_seq']/max(x['seq'],1)
    prey=float(np.mean([frac(st[k]) for k in (1,2,3)]))
    return prey-1.6*frac(st[4])-frac(st[6]),prey

def choose(rows):
    choices=[]
    for cut in (.50,.65,.75,.85,.90,.95,.98):
        st=metrics(rows,'score',cut)
        # Include crops of known animals even when frozen YOLO missed them.
        # This term is restricted to model selection, never used by the policy.
        ref=rank(metrics(rows,'reference',cut))
        proposal=rank(metrics(rows,'raw',cut))
        value=tuple(.35*a+.35*b+.30*c for a,b,c in zip(rank(st),ref,proposal))
        choices.append((value,-cut,st))
    value,negative,st=max(choices)
    return value,-negative,st

def compact(st):
    return ' '.join('%s=%d/%d'%(name,s['pass_n'],s['n']) for name,s in zip(CLASSES+('empty',),st) if s['n'])

@torch.inference_mode()
def archive_check(net,cut):
    # Blind replay after selection. Predictions come from the fixed B cache.
    import csv
    cache=BASE/'yolo_02_scoring'
    if not (cache/'course.jsonl').exists() or not (cache/'dual_aux_course.csv').exists():
        print('No replay cache')
        return
    with (cache/'dual_aux_course.csv').open() as f:
        cases={(r['run'],r['seed'],int(r['tick'])):r for r in csv.DictReader(f)
               if r['truth'] or (r['run']=='05' and r['seed']=='83' and 460<=int(r['tick'])<=616)}
    result=[]
    prev=None
    for line in (cache/'course.jsonl').read_text().splitlines():
        f=json.loads(line)
        key=f['run'],str(f['seed']),int(f['tick'])
        if key not in cases:continue
        r=cases[key]
        item=dict(run=key[0],seed=key[1],tick=key[2],label=r['truth'],old=int(r['permit']),new=0)
        if item['old']:
            if prev!=key[:2]:
                prev=key[:2]
                with np.load(BASE/('course_hunt_'+key[0])/key[1]/'frames.npz') as z:
                    frames=z['frames']
                    ticks=list(z['ticks'])
            b=json.loads(r['box'])
            assert any(d[:4]==b for d in f['d'])
            patch=crop(frames[ticks.index(key[2])],b)
            p=net(torch.from_numpy(patch[None])).softmax(1)[0]
            confidence=float(p[:4].sum())
            item.update(new=int(confidence>=cut),prey=confidence,kind=CLASSES[int(p.argmax())])
        result.append(item)
    assert len(result)==len(cases)
    (OUT/'archive.json').write_text(json.dumps(result,indent=2))
    for k,subset in [('prey',[r for r in result if r['label'] in CLASSES[:4]]),
                     ('wolf_window',[r for r in result if r['seed']=='83' and r['run']=='05' and 460<=r['tick']<=616])]:
        print('REPLAY',k,'before',sum(r['old'] for r in subset),'after',sum(r['new'] for r in subset))

def report(net,yolo,cut):
    for split in ('cal','test'):
        rows=score(net,dataset(yolo,split))
        result={name:metrics(rows,mode,t) for name,mode,t in (
            ('frozen_B','base',1),('B_plus_crop','score',cut),('search_plus_crop','loose',cut),
            ('objectness_only','raw',0),('objectness_plus_crop','raw',cut),
            ('reference_crop_only','reference',cut))}
        for key,st in result.items():print(split,key,compact(st))
        (OUT/(split+'_results.json')).write_text(json.dumps(dict(classes=CLASSES+('empty',),cut=cut,metrics=result,rows=rows),indent=2))
    assert digest(WEIGHT)==YOLO_SHA

def train():
    check=json.loads((OUT/'preflight.json').read_text())
    assert check['hashes']==sources()
    pool=pools()
    yolo=frozen()
    cal=dataset(yolo,'cal')
    net=Verifier().to(memory_format=torch.channels_last)
    rng=np.random.default_rng(SEED)
    epochs,steps=24,60
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,epochs=epochs,steps_per_epoch=steps,pct_start=.10,cycle_momentum=False)
    best=(-100.,0.)
    path=OUT/'crop_best.pt'
    assert not path.exists()
    with (OUT/'history.jsonl').open('x') as log:
        for epoch in range(1,epochs+1):
            guard()
            net.train()
            total=0.
            for step in range(1,steps+1):
                opt.zero_grad(set_to_none=True)
                l=loss(net,*batch(pool,rng))
                l.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
                opt.step()
                sched.step()
                total+=float(l.detach())
                if step==1 or step%20==0:
                    print('TRAIN %02d/%d step %02d/%d loss %.4f'%(epoch,epochs,step,steps,total/step))
            rows=score(net,cal)
            val,cut,st=choose(rows)
            print('CAL',epoch,'cut',cut,compact(st),'BEST' if val>best else '')
            print(json.dumps(dict(epoch=epoch,loss=total/steps,rank=val,cut=cut,metrics=st)),file=log,flush=True)
            if val>best:
                best=val
                tmp=path.with_suffix('.tmp')
                torch.save(dict(state_dict=net.state_dict(),epoch=epoch,cut=cut,classes=CLASSES),tmp)
                tmp.replace(path)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(ck['state_dict'])
    print('FROZEN epoch',ck['epoch'],'cut',ck['cut'])
    report(net,yolo,ck['cut'])
    archive_check(net,ck['cut'])
    print('COMPLETE',OUT)

def check():
    stats=audit()
    x,y=batch(pools(),np.random.default_rng(SEED))
    net=Verifier()
    l=loss(net,x,y)
    l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    rows=score(net,dataset(frozen(),'cal'))
    print('CAL frozen reference',compact(metrics(rows,'base',1)))
    print('CAL search frames',compact(metrics(rows,'loose',0)))
    print('CAL objectness frames',compact(metrics(rows,'raw',0)))
    assert any(r['base'] for r in rows if r['kind']<4)
    (OUT/'preflight.json').write_text(json.dumps(dict(stats=stats,hashes=sources(),seed=SEED),indent=2))
    print('CHECK OK')

if __name__=='__main__':
    guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    if sys.argv[1:]==['--train']:train()
    elif sys.argv[1:]==['--check']:check()
    else:raise ValueError('expected --check or --train')
