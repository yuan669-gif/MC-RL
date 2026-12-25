"""Supervise close-face confirmation using only existing non-course annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from near_wood import NearWood, features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'experiments/wood_yolo_01'
COURSE = {11,23,47,83,149,211,307,401,503,607}


def samples(records, frames, split):
    rng = np.random.default_rng(214)
    crops, y, groups, ids = [], [], [], []
    for i, rec in enumerate(records):
        if rec['split'] != split:
            continue
        rgb = frames[i]
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == rec['sha256']
        low = ((rgb.reshape(64,2,64,2,3).sum((1,3))+2)//4).astype('uint8')
        # Label the interior only. Neither the boxes nor the seed are model inputs.
        centers = {(x,y0) for x in (16,24,32,40,48) for y0 in (16,24,32,40,48)}
        for l,t,r,b in rec['boxes']:
            if r-l>=36 and b-t>=26:
                centers.add((int(np.clip(round((l+r)/4),16,48)),int(np.clip(round((t+b)/4),16,48))))
        for x,y0 in sorted(centers):
            pos = any(l+10<=2*x<=r-10 and t+10<=2*y0<=b-10 and r-l>=36 and b-t>=26
                      for l,t,r,b in rec['boxes'])
            if not pos and any(l-4<=2*x<=r+4 and t-4<=2*y0<=b+4 and r-l>23
                               for l,t,r,b in rec['boxes']):
                continue
            crop = low[y0-16:y0+16,x-16:x+16]
            variants = [crop]
            if split=='train':
                for _ in range(6 if pos else 1):
                    gamma = rng.uniform(.74,1.35)
                    g = rng.uniform(.8,1.19)*rng.uniform(.97,1.03,3)
                    variants.append(np.clip(255*g*(crop/255.)**gamma,0,255).astype('uint8'))
            for v in variants:
                crops.append(v)
                y.append(int(pos))
                ids.append(rec['id'])
                groups.append(rec['seed'])
    print(split,'patches',len(y),'positive',sum(y),'maps',len(set(groups)),flush=True)
    X = np.concatenate([features(crops[start:start+256]) for start in range(0,len(y),256)])
    return X, np.array(y), np.array(groups), np.array(ids)


def metrics(y,p,threshold,ids):
    hit = p>=threshold
    tp = int(y[hit].sum())
    fp = int(hit.sum())-tp
    return dict(precision=tp/max(1,tp+fp), recall=tp/max(1,int(y.sum())),
                tp=tp,fp=fp,positive=int(y.sum()),negative=int(len(y)-y.sum()),
                detected_frames=len(set(ids[hit & (y==1)])),positive_frames=len(set(ids[y==1])))


def export(model,path,threshold):
    trees = [e.tree_ for e in model.estimators_]
    size = max(t.node_count for t in trees)
    shape = len(trees),size
    d = {k:np.zeros(shape,dtype='i4' if k in ('idx','left','right') else 'f8')
         for k in ('idx','left','right','cut','value')}
    for i,t in enumerate(trees):
        j = np.arange(t.node_count)
        d['idx'][i,j] = np.maximum(0,t.feature)
        d['cut'][i,j] = t.threshold
        d['left'][i,j] = np.where(t.children_left<0,j,t.children_left)
        d['right'][i,j] = np.where(t.children_right<0,j,t.children_right)
        v = t.value[:,0]
        d['value'][i,j] = v[:,1]/v.sum(axis=1)
    np.savez_compressed(path,**d,depth=max(t.max_depth for t in trees),threshold=threshold)


def train(out):
    out.mkdir(exist_ok=False)
    records = json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    frames = np.load(DATA/'frames.npy',mmap_mode='r')
    splits = {s:sorted({r['seed'] for r in records if r['split']==s}) for s in ('train','val','test')}
    seeds = sum(splits.values(),[])
    assert len(set(seeds))==len(seeds) and not COURSE.intersection(seeds)
    print('NEAR_WOOD RGB classifier | training maps',splits['train'],flush=True)
    X,y,maps,_ = samples(records,frames,'train')
    V,labels,_,vid = samples(records,frames,'val')
    # Each map has limited leverage. Positives are oversampled by exposure jitter.
    w = np.array([1/np.sqrt((maps==s).sum()) for s in maps])
    clf = ExtraTreesClassifier(n_estimators=32,max_depth=16,min_samples_leaf=2,
             class_weight='balanced',max_features=18,random_state=824,n_jobs=2,warm_start=True)
    best = None
    for trees in (32,64,96,128):
        clf.set_params(n_estimators=trees)
        clf.fit(X,y,sample_weight=w)
        p = clf.predict_proba(V)[:,1]
        for cut in np.arange(.4,.991,.01):
            row = metrics(labels,p,cut,vid)
            pre,rec = row['precision'],row['recall']
            rank = (pre>=.90,1.25*pre*rec/max(1e-9,.25*pre+rec),pre,float(cut))
            if best is None or rank>best:
                best = rank
                selected = dict(trees=trees,cut=float(cut),val=row)
                saved_p = p.copy()
        if selected['trees']==trees:
            export(clf,out/'candidate.npz',selected['cut'])
        print('trees',trees,'selected',selected,flush=True)
    model = NearWood(out/'candidate.npz')
    assert np.max(abs(model.score(V)-saved_p))<1e-6
    T,ty,tm,tid = samples(records,frames,'test')
    q = model.score(T)
    test = metrics(ty,q,model.threshold,tid)
    split_results = {int(s):metrics(ty[tm==s],q[tm==s],model.threshold,tid[tm==s]) for s in np.unique(tm)}
    accepted = (selected['val']['precision']>=.9 and test['precision']>=.85 and
                test['recall']>=.30 and test['detected_frames']>=4)
    report = dict(splits=splits,selected=selected,test=test,per_test_map=split_results,
                  accepted=bool(accepted),online_steps=0,training_patches=len(y),source='wood_yolo_01',
                  note='Overlapping RGB crops from annotated boxes. Not gameplay or exact ray labels.')
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('TEST',test,'accepted',accepted,'export parity OK',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    train(p.parse_args().output)
