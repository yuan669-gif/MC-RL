"""Read-only offline review. No threshold selection on held-out images."""
import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch

root = Path(__file__).resolve().parent
data = root.parent
run = root/'run01'
h = data.parent/'hunt_20261214/native_128'
sys.path.insert(0, str(data/'pi2_batch01'))
import train_serial as tr
torch.set_num_threads(4)
torch.manual_seed(58420)
read = lambda p: json.loads(p.read_text(encoding='utf8'))
classes = tr.META['classes']
rows = []

def dataset(task):
    im, gt, groups = tr.inputs(task,'val')
    for x, boxes, g in zip(im,gt,groups):
        yield 'val', str(g), x, [(classes[task][int(b[4])],b[:4]) for b in boxes if b[4]>=0]
    if task=='wood03':
        p=data/'trunk_expanded'
        for x,m in zip(np.load(p/'frames.npy',mmap_mode='r'),read(p/'manifest.json')):
            if m['split']=='test':
                yield 'wood',str(m['seed']),x,[('trunk',b) for b in m['boxes']]
        return
    if task=='hunt06':
        for seed in (9869,9870,9871):
            p=h/'yolo_03_hunt/20261218_01/data/new'/('%d.npz'%seed)
            with np.load(p) as z:
                labels = defaultdict(list)
                for j,k,b in zip(z['object_frame'],z['object_species'],z['object_box']):
                    labels[int(j)].append((str(k),b))
                assert set(z['frame_split'])=={'test'}
                for i,x in enumerate(z['pov']):
                    yield 'legacy',str(seed),x,labels[i]
    with np.load(h/'hunt04/9913/pairs.npz') as z:
        for x,bg,k,b,red in zip(*(z[key] for key in ('im','bg','kind','box','red'))):
            yield '9913','flash' if red else 'normal',x,[(str(k),b)]
            if not red:yield 'paired','9913',bg,[]
    for x in np.load(h/'hunt04/hard_v1/9943/empty.npz')['frames']:
        yield 'hard','9943',x,[]
    for seed in (58428,58429):
        with np.load(data/'close01'/str(seed)/'samples.npz') as z:
            for x,k,b,red in zip(*(z[key] for key in ('im','kind','box','red'))):
                yield 'close',str(seed)+('_flash' if red else ''),x,[(str(k),b)]
    for source in ['regions_optional','course_optional']:
        with np.load(data/(source+'.npz')) as z:
            for x,m in zip(z['im'],read(data/(source+'.json'))):
                k=m['kind'].replace('_flash','').replace('_normal','')
                if k=='horse' and task=='hunt06': k='other'
                yield 'course',str(m['seed'])+'_'+m['kind'],x,[(k,m['box'])]

@torch.inference_mode()
def predict(task,model,images):
    model.eval()
    for start in range(0,len(images),48):
        x=torch.from_numpy(np.stack(images[start:start+48]))
        dets=[]
        for s,o in enumerate(model(x)[:2]):
            y,xg=torch.meshgrid(torch.arange(o.size(1)),torch.arange(o.size(2)),indexing='ij')
            decode=tr.trunk.decode if task=='wood03' else tr.animal.decode
            boxes=decode(o,s,torch.stack([xg,y],-1).float()).clamp(0,128)
            score=o[...,4].sigmoid()
            kind=torch.zeros_like(score)
            if task!='wood03':
                conf,kind=o[...,5:].softmax(-1).max(-1)
                score=score*conf
            dets.append(torch.cat((boxes,score[...,None],kind.float()[...,None]),-1).flatten(1,2))
        allboxes=torch.cat(dets,1)
        yield from allboxes[torch.arange(len(x)),allboxes[:,:,4].argmax(1)].numpy()

def score(rs):
    n=len(rs)
    pos=sum(r['pos'] for r in rs)
    tp=sum(r['hit'] for r in rs)
    pred=sum(r['on'] for r in rs)
    fp=sum(r['on'] and not r['pos'] for r in rs)
    return dict(n=n,pos=pos,tp=tp,pred=pred,neg=n-pos,fp=fp,f1=round(2*tp/max(1,pos+pred),6))

report={}
for task in (classes if __name__=='__main__' else ()):
    examples=list(dataset(task))
    seen={hashlib.sha256(x.tobytes()).digest() for x in tr.inputs(task,'train')[0]}
    for s,g,x,gt in examples:
        if s=='val': seen.add(hashlib.sha256(x.tobytes()).digest())
    filtered=[r for r in examples if r[0]=='val' or hashlib.sha256(r[2].tobytes()).digest() not in seen]
    print(task,'excluded overlaps',len(examples)-len(filtered),flush=True)
    examples=filtered
    p=run/'results'/task
    m=tr.network(task)
    records=[json.loads(l) for l in (p/'metrics.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in records]==list(range(1,tr.CONFIG[task][0]+1))
    for file in ['last','best']:
        ck=torch.load(p/(file+'.pt'),map_location='cpu',weights_only=True)
        assert ck['classes']==classes[task]
        assert all(torch.isfinite(z).all() for z in ck['state_dict'].values())
        m.load_state_dict(ck['state_dict'],strict=True)
        expected=records[-1] if file=='last' else max(records,key=lambda r:(r['top1_f1'],-r['val_loss']))
        assert ck['epoch']==expected['epoch']
        assert ck['val']=={k:v for k,v in expected.items() if k not in ('epoch','train_loss')}
    for tag,model,cut in ([(task+'_init',tr.network(task),.25 if task=='wood03' else .35)] if task!='close01' else [])+[(task,m,ck['val']['cut'])]:
        report[tag]={}
        outputs=list(predict(task,model,[r[2] for r in examples]))
        assert len(outputs)==len(examples)
        for idx,((src,group,x,gt),pred) in enumerate(zip(examples,outputs)):
            kind=classes[task][int(pred[5])]
            a,b,c,d,conf=map(float,pred[:5])
            target=','.join(sorted(set(k for k,_ in gt)))
            iou=0.
            center=False
            for k,(u,v,w,t) in gt:
                if k!=kind:continue
                inter=max(0,min(c,w)-max(a,u))*max(0,min(d,t)-max(b,v))
                iou=max(iou,inter/max(1e-8,(c-a)*(d-b)+(w-u)*(t-v)-inter))
                center |= bool(u<=(a+c)/2<w and v<=(b+d)/2<t)
            rows.append(dict(model=tag,src=src,group=group,idx=idx,target=target,kind=kind,score=conf,
                        pos=int(any(k in classes[task] for k,_ in gt)),cut=cut,on=int(conf>=cut),
                        hit=int(conf>=cut and iou>=.5),iou=iou,center=int(conf>=cut and center),
                        left=a,top=b,right=c,bottom=d))
        for src in sorted(set(r[0] for r in examples)):
            rs=[r for r in rows if r['model']==tag and r['src']==src]
            assert len(rs)==sum(r[0]==src for r in examples)
            # Course frames have region labels only. Unmatched boxes elsewhere
            # cannot be treated as false positives on empty backgrounds.
            if src=='course':
                by_region={}
                for key in sorted(set(r['target'] for r in rs)):
                    part=[r for r in rs if r['target']==key]
                    by_region[key]=dict(n=len(part),hit=sum(r['hit'] for r in part),
                                        top=Counter(r['kind'] if r['on'] else 'none' for r in part))
                report[tag][src]=by_region
                continue
            summary=score(rs)
            if src=='val' and tag==task:
                assert abs(summary['f1']-ck['val']['top1_f1'])<1e-5
            print(tag,src,summary,flush=True)
            report[tag][src]=summary
if __name__=='__main__':
    with (run/'predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (run/'review.json').write_text(json.dumps(report,indent=2))
