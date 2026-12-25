"""Merge hand-reviewed native observations and map-disjoint legacy examples."""
import hashlib
import json
import numpy as np
from pages import HERE, OLD, pages

COURSE = {11,23,47,83,149,211,307,401,503,607}
SPLITS = ('train','val','test')


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def build():
    labels = {}
    for code in 'bhnpw':
        for line in (HERE/(code+'.txt')).read_text(encoding='utf8').splitlines():
            key,*numbers = line.split()
            assert key.startswith(code) and key not in labels, key
            boxes = np.array(numbers,int).reshape(-1,4)
            assert (boxes>=0).all() and (boxes<=128).all() and (boxes[:,2:]>boxes[:,:2]).all(),key
            labels[key] = boxes.tolist()
    rows=json.loads((OLD/'manifest.json').read_text())
    frames=list(np.load(OLD/'frames.npy'))
    assert len(rows)==len(frames)
    seen={}
    by_map={}
    for r,f in zip(rows,frames):
        assert r['sha256']==digest(f)
        seen[r['sha256']]=r['split']
        assert by_map.setdefault(r['seed'],r['split'])==r['split']
        r['group']='old'
    duplicates=[]
    for page,items in pages():
        for j,(f,(_,meta)) in enumerate(items):
            key=page+'_'+str(j)
            if key not in labels:
                continue
            boxes=labels.pop(key)
            seed,split=meta['seed'],meta['split']
            assert by_map.setdefault(seed,split)==split
            sha=digest(f)
            if sha in seen:
                duplicates.append(key)
                continue
            seen[sha]=split
            rows.append(dict(meta, id=key, boxes=boxes, sha256=sha, group=key[0]))
            frames.append(f)
    assert not labels and not COURSE.intersection(by_map)
    assert all(s in SPLITS for s in by_map.values())
    assert len({r['id'] for r in rows})==len(rows)
    stats=dict(duplicates=duplicates)
    for split in SPLITS:
        group=[r for r in rows if r['split']==split]
        stats[split]=dict(maps=sorted(set(r['seed'] for r in group)),frames=len(group),
            positive=sum(bool(r['boxes']) for r in group),boxes=sum(len(r['boxes']) for r in group),
            native=sum(r['width']==128 for r in group),backgrounds=sum(not r['boxes'] for r in group))
        print(split,stats[split])
    print('Duplicate frames excluded',len(duplicates))
    (HERE/'manifest.json').write_text(json.dumps(rows,indent=1))
    (HERE/'data_summary.json').write_text(json.dumps(stats,indent=1))
    np.save(HERE/'frames.npy',np.stack(frames))


if __name__=='__main__':
    build()
