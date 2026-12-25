"""Local CAL only for new thresholds. TEST and course are diagnostic replays."""
from pathlib import Path
import csv,json,math
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
K=['cow','pig','sheep','chicken','wolf','other','bg']
def dump(name,items):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

def center(d):
    return (d[0]+d[2])/2,(d[1]+d[3])/2

def inside(d,b):
    x,y=center(d)
    return b[0]<=x<=b[2] and b[1]<=y<=b[3]

def iou(a,b):
    inter=math.prod(max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in range(2))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-9)

def scores(d):
    obj=d[4]
    aux=d[5]/obj
    mass=sum(d[6:10])
    return [obj,d[5],obj*mass,aux,mass,min(aux,mass)]

def table(arm,split):
    rows=json.loads((P/(arm+'_'+split+'.json')).read_text())
    data=[]
    for f in rows:
        for box,k in f['objects'] or [(None,6)]:
            good=[d for d in f['d'] if box is None or inside(d,box)]
            old=max([d[5] for d in f['old'] if box is None or inside(d,box)] or [0.])
            best=max(f['d'],key=lambda d:iou(d,box),default=None) if box else None
            loc=best is not None and iou(best,box)>=.5
            same=loc and np.argmax(best[6:])==k
            data.append((k,good,old,dict(seq=f['sequence'],group=f['group'],kind=K[k],
                located=loc,correct=same,old=old,inside=bool(best and inside(best,box)),
                **dict(zip(['obj','product','sum_score','aux','mass','joint'],scores(best) if best else [0]*6)))))
    return data

def matrix(data):
    a=np.zeros((len(data),16,6))
    for i,(_,cands,*_) in enumerate(data):
        for j,d in enumerate(cands):
            a[i,j]=scores(d)
    return np.array([r[0] for r in data]),a

def decision(a,rule):
    col,oc,cut=rule
    return (a[...,0]>=oc)&(a[...,col]>=cut)

def summary(k,passed):
    return [int(passed[k<4].sum())]+[int(passed[k==i].sum()) for i in range(7)]

def calibrate(arm,strict=False):
    k,a=matrix(table(arm,'cal'))
    # Each rule maximizes prey recall with the same constraints. No tracking in calibration.
    configs={}
    for name,col in [('product',1),('class_sum',2),('dual_aux',3),('dual_class',4),('joint',5)]:
        if arm=='A' and name not in ('class_sum','dual_class'):continue
        for phase in ['search','attack']:
            best=None
            for oc in ([.05] if col<3 else [.15,.25,.35,.45,.55,.65,.75]):
                s=np.where(a[:,:,0]>=oc,a[:,:,col],0).max(1)
                for t in range(10,101):
                    rule=(col,oc,t/100)
                    p=s>=rule[-1]
                    wolf=int(p[k==4].sum())
                    other=int(p[k==5].sum())
                    bg=int(p[k==6].sum())
                    if phase=='attack':
                        if wolf or bg>.01*(k==6).sum() or (strict and other):continue
                    elif bg>.05*(k==6).sum():continue
                    rank=(int(p[k<4].sum()),-wolf,-other,-bg,oc,-t)
                    if best is None or rank>best[0]:
                        best=(rank,rule,summary(k,p))
            configs[phase+'_'+name]=dict(rule=best[1],cal=best[2])
    return configs

def assess(arm,cfg):
    data=table(arm,'test')
    k,a=matrix(data)
    cut=.76 if arm=='B' else .84
    old=np.array([r[2]>=cut for r in data])
    assert summary(k,old)==([220,57,59,84,20,1,0,0] if arm=='B' else [177,52,43,63,19,0,0,0])
    print(arm,'denom',summary(k,k>=0))
    rows=[r[3] for r in data]
    dump(arm+'_matched.csv',rows)
    print('correct but rejected',Counter('off_center' if not r['inside'] else 'obj_below_cut' if r['obj']<cut else 'product_below_cut' if r['product']<cut else 'suppressed' for r in rows if r['kind'] in K[:4] and r['correct'] and r['old']<cut))
    result=[]
    for name,v in cfg.items():
        passed=decision(a,v['rule']).any(1)
        stats=summary(k,passed)
        print(name,v['rule'],stats)
        result.append(dict(arm=arm,scheme=name,obj=v['rule'][1],cut=v['rule'][2],**dict(zip(['prey']+K,stats))))
    return result

def covers(d):
    return d[0]<=64<d[2] and d[1]<=64<d[3]

def link(a,b):
    return iou(a,b)>=.2 or math.dist(center(a),center(b))<=6

def replay(cfg):
    # Single-target prototype. A recent nonprey observation only vetoes a strike.
    labels={(r['run'],int(r['seed']),int(r['tick'])):r['truth'] for r in csv.DictReader((P.parent/'yolo_01_scoring/course_attempts_scoring.csv').open())}
    raw=[json.loads(s) for s in (P/'course.jsonl').read_text().splitlines()]
    assert len(raw)==5400 and len(labels)==67
    attempts=[]
    for method in ('product','dual_aux','dual_class','joint'):
        search=cfg['search_'+method]['rule']
        attack=cfg['attack_'+method]['rule']
        prev=None
        out=[]
        for f in raw:
            run,seed,t,ds=f['run'],f['seed'],f['tick'],f['d']
            if prev!=(run,seed):
                track=None
                veto=[]
                count=0
                last=-100
                prev=run,seed
            veto=[(d,u) for d,u in veto if t-u<=12]
            for d in ds:
                if d[4]>=.35 and sum(d[10:])>=.7:veto.append((d,t))
            def ok(d,rule):
                i,o,c=rule
                return d[4]>=o and scores(d)[i]>=c
            usable=[d for d in ds if ok(d,search) and np.argmax(d[6:])<4]
            matched=[d for d in usable if track and t-last<=8 and link(track,d)]
            det=None
            if matched:
                det=max(matched,key=lambda d:iou(track,d))
                count+=1
            elif usable:
                det=max(usable,key=lambda d:scores(d)[search[0]])
                count=1
            if det:
                track,last=det,t
            elif t-last>4:
                track=None
                count=0
            neg=bool(det and any(link(det,d) or covers(d) for d,_ in veto))
            align=bool(det and covers(det))
            strong=bool(det and ok(det,attack))
            ready=align and strong and count>=2
            label=labels.get((run,seed,t),'')
            row=dict(method=method,run=run,seed=seed,tick=t,truth=label,active=int(track is not None),
                     fresh=int(bool(det)),center=int(align),strong=int(strong),veto=int(neg),
                     confirmed=int(count>=2),before_veto=int(ready),permit=int(ready and not neg),
                     kind=K[int(np.argmax(det[6:]))] if det else '',box=det[:4] if det else [])
            out.append(row)
            if label: attempts.append(row)
        dump(method+'_course.csv',out)
        for group in (K[:4],['background','unclear'],['wolf']):
            rr=[r for r in out if r['truth'] in group]
            print(method,group[0],len(rr),[sum(r[q] for r in rr) for q in ['fresh','center','strong','before_veto','permit']])
        assert all(not r['permit'] or r['center'] and r['fresh'] and r['confirmed'] and not r['veto'] for r in out)
    dump('attempts.csv',attempts)

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(P.parents[3]))
    from run_wood_navigation import guard
    guard()
    strict={arm:calibrate(arm,True) for arm in 'AB'}
    (P/'strict_calibration.json').write_text(json.dumps(strict,indent=2))
    dump('strict_diagnostic.csv',sum([assess(arm,strict[arm]) for arm in 'AB'],[]))
    cfg={arm:calibrate(arm) for arm in 'AB'}
    (P/'calibration.json').write_text(json.dumps(cfg,indent=2))
    dump('diagnostic.csv',sum([assess(arm,cfg[arm]) for arm in 'AB'],[]))
    replay(cfg['B'])
