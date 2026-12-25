"""Fine-tune wood YOLO 01 on new maps. Never change the deployed detector."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'wood_yolo_01'
sys.path.insert(0,str(OLD))
from train import TrunkYOLO, torch, nn, cv2, augment, evaluate, loss, iou

SEED = 6226
EPOCHS, STEPS = 24, 56
COURSE = {11,23,47,83,149,211,307,401,503,607}
ORIGINAL = 'cd6f4cdd6ad4718c4271cae95d4cba19389a7c82973ff612e93d1b80d934232f'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(split):
    rows = json.loads((HERE/'manifest.json').read_text())
    rgb = np.load(HERE/'frames.npy', mmap_mode='r')
    assert len(rows)==len(rgb)==len(set(r['sha256'] for r in rows))
    owner, data = {}, []
    for r,f in zip(rows,rgb):
        assert r['seed'] not in COURSE and owner.setdefault(r['seed'],r['split'])==r['split']
        if r['split']!=split:
            continue
        assert hashlib.sha256(f.tobytes()).hexdigest()==r['sha256']
        data.append((f,np.array(r['boxes'],np.float32).reshape(-1,4),r))
    return data


def score_rows(model, data):
    rows=[]
    for pred, gt, meta in evaluate(model,data):
        # Predictions come in descending score order. A cutoff keeps a prefix,
        # so one greedy match pass suffices for all candidate thresholds.
        order = list(range(len(gt)))
        hits=[]
        for box in pred:
            hit=-1
            if order:
                vals=iou(box[:4],gt[order])
                j=int(vals.argmax())
                if vals[j]>=.50:
                    hit=order.pop(j)
            hits.append(hit)
        center=False
        if len(pred):
            x,y=((pred[0,:2]+pred[0,2:4])/2).tolist()
            center=any(a<=x<c and b<=y<d for a,b,c,d in meta['boxes'])
        rows.append(dict(id=meta['id'],seed=meta['seed'],group=meta['group'],
                         width=meta['width'],gt=meta['boxes'],pred=pred.tolist(),
                         hits=hits,center=center))
    return rows


def stats(rows,cut):
    tp=fp=positive=detected=localized=bg=alert=boxes=0
    edge=edge_tp=thin=thin_tp=one_shot=false_one_shot=0
    for r in rows:
        pred=r['pred']
        n=sum(b[4]>=cut for b in pred)
        matches={k for k in r['hits'][:n] if k>=0}
        tp+=len(matches)
        fp+=n-len(matches)
        boxes+=len(r['gt'])
        if r['gt']:
            positive+=1
            detected+=bool(matches)
            localized+=int(n>0 and r['center'])
        else:
            bg+=1
            alert+=int(n>0)
        for j,(x,y,u,v) in enumerate(r['gt']):
            if x<=3 or u>=125:
                edge+=1
                edge_tp+=j in matches
            if u-x<=12:
                thin+=1
                thin_tp+=j in matches
        if n:
            x,y,u,v,p=pred[0]
            if p>=.65 and v-y>=max(10,1.15*(u-x)) and (v+y)/2<96:
                one_shot+=int(r['center'])
                false_one_shot+=int(not r['gt'])
    return dict(cut=float(cut),precision=tp/max(1,tp+fp),recall=tp/max(1,boxes),
                f1=2*tp/max(1,boxes+tp+fp),tp=tp,fp=fp,boxes=boxes,detected=detected,
                localized=localized,positive=positive,backgrounds=bg,alerts=alert,
                edge_tp=edge_tp,edge=edge,thin_tp=thin_tp,thin=thin,
                one_shot=one_shot,false_one_shot=false_one_shot)


def report(rows,cut,full=False):
    result={'all':stats(rows,cut)}
    for name,sub in [('original',[r for r in rows if r['group']=='old']),
                     ('added',[r for r in rows if r['group']!='old'])]:
        result[name]=stats(sub,cut)
    if full:
        result['native']=stats([r for r in rows if r['width']==128],cut)
        result['maps']={int(k):stats([r for r in rows if r['seed']==k],cut)
                        for k in sorted(set(r['seed'] for r in rows))}
    return result


def rank(r,baseline):
    def quality(a):
        return (.36*a['f1']+.40*a['localized']/max(1,a['positive'])+
                .12*a['edge_tp']/max(1,a['edge'])+.12*a['thin_tp']/max(1,a['thin'])
                -.55*a['alerts']/max(1,a['backgrounds'])
                -.30*a['false_one_shot']/max(1,a['backgrounds']))
    a,b=r['all'],baseline['all']
    # Protect the original mixed forests even when new controlled birches
    # dominate the pooled count. Only validation results enter this choice.
    ok=(a['alerts']<=b['alerts'] and a['localized']>=b['localized'] and
        a['false_one_shot']<=b['false_one_shot'] and
        r['original']['localized']>=baseline['original']['localized'] and
        a['precision']>=.80)
    return (int(ok),.5*quality(r['original'])+.5*quality(r['added']),a['recall'])


def make_batcher(data, rows):
    # Allocate six original positives per batch and limit repeated layouts.
    # Mine ambiguous backgrounds only on explicitly reviewed empty frames.
    pools={k:[] for k in ('forest','native','brown','hard','edge','empty','oldneg','mistake','shore')}
    for ex,r in zip(data,rows):
        f,gt,meta=ex
        group=r['group']
        if not len(gt):
            pools['empty'].append(ex)
            if group=='old':pools['oldneg'].append(ex)
            if r['pred'] and r['pred'][0][4]>=.18:pools['mistake'].append(ex)
            if group in ('h','n'):pools['shore'].append(ex)
            continue
        if group=='old':pools['forest'].append(ex)
        if group in ('b','h','w'):pools['native'].append(ex)
        if group in ('p','n'):pools['brown'].append(ex)
        if group!='w' and any(x<=4 or u>=124 or u-x<=12 for x,y,u,v in gt):
            pools['edge'].append(ex)
        if not r['center'] or r['pred'][0][4]<.40:
            pools['hard'].append(ex)
    print('Training pool counts (overlap allowed)',{k:len(v) for k,v in pools.items()},flush=True)
    if not pools['mistake']:pools['mistake']=pools['empty']
    if not pools['hard']:pools['hard']=pools['forest']
    slots=['forest']*6+['native','native','brown','edge','hard',
                        'empty','oldneg','mistake','shore','empty']
    def batch():
        fxs=[]
        targets=[]
        for group in slots:
            f,boxes=augment(random.choice(pools[group]))
            # Simulate partial leaf occlusion without obscuring the full log.
            if group in ('edge','forest','brown','hard') and len(boxes) and random.random()<.28:
                x,y,u,v=map(int,random.choice(boxes))
                if u-x>=9 and v-y>=12:
                    w=random.randint(1,max(1,(u-x)//4))
                    left=random.choice([x,u-w])
                    patch=f[y:v,left:left+w].astype('f')
                    green=np.random.uniform(.55,1.12,(v-y,w,1))*[33,94,22]
                    f[y:v,left:left+w]=np.clip(.32*patch+.68*green,0,255).astype('uint8')
            fxs.append(f)
            targets.append(boxes)
        return torch.from_numpy(np.stack(fxs)),targets
    return batch


def original():
    assert sha(OLD/'best.pt')==ORIGINAL
    ck=torch.load(OLD/'best.pt',map_location='cpu',weights_only=True)
    assert ck['val']['cut']==.40 and ck['epoch']==22
    net=TrunkYOLO()
    net.load_state_dict(ck['state_dict'])
    return net


def show(label,r):
    a=r['all']
    print(label,'cut={cut:.2f} P={precision:.3f} R={recall:.3f} F1={f1:.3f} '
          'center={localized}/{positive} false={alerts}/{backgrounds} '
          'edge={edge_tp}/{edge} thin={thin_tp}/{thin}'.format(**a),flush=True)


def fit():
    sys.path.insert(0,str(HERE.parents[1]))
    from run_wood_navigation import guard
    guard()
    assert not any((HERE/n).exists() for n in ('best.pt','metrics.jsonl','comparison.json'))
    train,val=load('train'),load('val')
    net=original()
    baseline=report(score_rows(net,val),.40)
    show('YOLO 01 validation',baseline)
    batch=make_batcher(train,score_rows(net,train))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,.00055,epochs=EPOCHS,steps_per_epoch=STEPS,pct_start=.16)
    print('TRAIN',len(train),'VAL',len(val),'CPU 3 threads | no course maps or online steps',flush=True)
    best=None
    start=time.monotonic()
    with (HERE/'metrics.jsonl').open('x',buffering=1) as log:
        for epoch in range(1,EPOCHS+1):
            net.train()
            losses=[]
            for i in range(1,STEPS+1):
                x,b=batch()
                optimizer.zero_grad(set_to_none=True)
                z=loss(net(x),b)
                if not torch.isfinite(z):raise ValueError('Invalid loss')
                z.backward()
                nn.utils.clip_grad_norm_(net.parameters(),5.)
                optimizer.step()
                schedule.step()
                losses.append(z.item())
                if i in (1,28,56):
                    print(f'epoch {epoch:02}/{EPOCHS} step {i:02}/{STEPS} loss {np.mean(losses):.4f} '
                          f'elapsed {time.monotonic()-start:.1f}s',flush=True)
            rows=score_rows(net,val)
            metrics=max((report(rows,c/100) for c in range(30,66,2)),key=lambda r:rank(r,baseline))
            key=rank(metrics,baseline)
            changed=best is None or key>best
            if changed:
                best=key
                ck=dict(epoch=epoch,val=metrics['all'],seed=SEED,state_dict=net.state_dict(),
                        source=ORIGINAL,manifest_sha256=sha(HERE/'manifest.json'),classes=['trunk'])
                torch.save(ck,HERE/'pending.pt')
                os.replace(HERE/'pending.pt',HERE/'best.pt')
            print(json.dumps(dict(epoch=epoch,loss=float(np.mean(losses)),val=metrics,
                                  best=changed,eligible=bool(key[0]))),file=log)
            show('VAL BEST' if changed else 'VAL',metrics)
    ck=torch.load(HERE/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['state_dict'])
    base=original()
    out=dict(epoch=ck['epoch'],sha256=sha(HERE/'best.pt'),source=ORIGINAL,online_steps=0)
    for split,examples in [('val',val),('test',load('test'))]:
        summary={}
        for version,model,cut in [('old',base,.40),('new',net,ck['val']['cut'])]:
            rows=score_rows(model,examples)
            total=report(rows,cut,True)
            if split=='val' and version=='new':assert total['all']==ck['val']
            (HERE/f'{split}_{version}.json').write_text(json.dumps(rows))
            summary[version]=total
            show(split+' '+version,total)
        out[split]=summary
    prev,cur=out['test']['old'],out['test']['new']
    def protected(group):
        a,b=prev[group],cur[group]
        return (b['alerts']<=a['alerts'] and b['localized']>=a['localized']
                and b['false_one_shot']<=a['false_one_shot'])
    out['candidate_pass']=bool(best[0] and protected('all') and protected('original') and
        protected('native') and cur['all']['f1']>=prev['all']['f1'] and
        cur['all']['recall']>=prev['all']['recall'] and
        (cur['all']['localized']>prev['all']['localized'] or cur['all']['alerts']<prev['all']['alerts']))
    (HERE/'comparison.json').write_text(json.dumps(out,indent=2))
    print('COMPLETE epoch',out['epoch'],'candidate_pass',out['candidate_pass'],'deployment unchanged',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.train:
        fit()
    else:
        train=load('train')
        val=load('val')
        net=original()
        rows=score_rows(net,train)
        x,b=make_batcher(train,rows)()
        with torch.no_grad():
            assert torch.isfinite(loss(net.eval()(x),b))
        stats01=report(score_rows(net,val),.40)
        show('PREFLIGHT (no update)',stats01)
        assert stats01['original']['tp']==56 and stats01['original']['boxes']==81
        print('PREFLIGHT_OK')
