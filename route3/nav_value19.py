"""Predict forward progress over the next 24 ticks from one standard frame."""
import numpy as np
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def features(im):
    a=im[16:112:2,28:100:2].astype('f')/255.
    r,g,b=a.transpose(2,0,1)
    lum=(r+g+b)/3
    masks=np.stack([lum,lum<.17,(g>r*1.13)&(g>b*1.1),(b>g*1.12)&(b>r*1.25),r>g*1.12],2)
    out=[]
    for p in np.array_split(masks,4,axis=0):
        out.extend(p.mean((0,1)))
        out.extend(p.std((0,1)))
        out.extend(np.abs(np.diff(p,axis=0)).mean((0,1)))
        out.extend(np.abs(np.diff(p,axis=1)).mean((0,1)))
    return np.array(out)
def samples(p):
    a=list(map(json.loads,(p/'trace.jsonl').open()))
    z=np.load(p/'frames.npz')
    frames=z['frames']
    index={t:i for i,t in enumerate(z['ticks'])}
    ticks=np.array([x['tick'] for x in a])
    x=[];y=[];start=-10
    for i,r in enumerate(a):
        t=r['tick'];s=r['state']
        if r['macro']!='explore' or t-start<8 or abs(s['pitch']-8)>12 or t not in index:continue
        j=np.searchsorted(ticks,t+24)
        if j>=len(a) or ticks[j]-t>32 or a[j]['phase']!='explore':continue
        q=a[j]['state'];yaw=np.deg2rad(s['yaw'])
        disp=-(q['x']-s['x'])*np.sin(yaw)+(q['z']-s['z'])*np.cos(yaw)
        x.append(features(frames[index[t]]))
        y.append(int(disp>=1 and q['life']>=s['life']))
        start=t
    return x,y
if __name__=='__main__':
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score,balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    xx=[];yy=[];gg=[]
    for folder in ['teacher18','teacher18b','nav_demo19']:
        for p in sorted((HERE/folder).glob('*/trace.jsonl')):
            x,y=samples(p.parent)
            xx.extend(x);yy.extend(y);gg.extend([int(p.parent.name)]*len(y))
    x,y,g=map(np.array,(xx,yy,gg))
    def fit(idx):
        w=np.array([1/(g==s).sum() for s in g[idx]])
        return ExtraTreesClassifier(n_estimators=80,min_samples_leaf=4,max_depth=7,random_state=0,class_weight='balanced').fit(x[idx],y[idx],sample_weight=w)
    pred=np.zeros(len(g))
    for tr,te in LeaveOneGroupOut().split(x,y,g):
        pred[te]=fit(tr).predict_proba(x[te])[:,1]
        print(g[te[0]],len(te),y[te].sum(),round(roc_auc_score(y[te],pred[te]),3) if len(np.unique(y[te]))>1 else '-')
    print('total',len(y),y.sum(),'auc',roc_auc_score(y,pred),'balanced',balanced_accuracy_score(y,pred>=.5))
    model=fit(np.arange(len(y)))
    for folder in ('event19_live','movement19'):
        for seed in ([78201] if folder=='event19_live' else [78201,78101,78112]):
            a,b=samples(HERE/folder/str(seed))
            if a and len(set(b))>1:
                pr=model.predict_proba(a)[:,1]
                print(folder,seed,len(a),sum(b),roc_auc_score(b,pr),balanced_accuracy_score(b,pr>=.5))
