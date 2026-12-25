"""Build train-only augmentation and keep the original two evaluation sets byte-identical."""
from collections import Counter
import json
from prepare import OUT, np, Image, sheet
from finalize import overlay,sha,read


def overlaps(a,b):
    x,y,u,v=a
    i,j,r,s=b
    inter=max(0,min(u,r)-max(x,i))*max(0,min(v,s)-max(y,j))
    return inter/min((u-x)*(v-y),(r-i)*(s-j))>.50


def select(targets):
    logs=[t for t in targets if t['kind']=='trunk']
    boxes=[]
    for t in logs:
        x,y,u,v=t['box']
        if min(u-x,v-y)<4 or t['depth']>42:
            continue
        # Drop a whole ambiguous crop rather than teach that a large visible log is empty.
        if t['density']<.50 or t['cells']<8 or (u-x)>2*(v-y):
            return None
        if any(overlaps(b,t['box']) for b in boxes):
            return None
        boxes.append(t['box'])
    if not boxes or not any((u-x)>=6 and (v-y)>=9 for x,y,u,v in boxes):
        return None
    return boxes


def build():
    mixed=OUT/'trunk_mixed'
    base=read('trunk_mixed/manifest')
    frames=list(np.load(mixed/'frames.npy',mmap_mode='r'))
    assert all(sha(f)==r['sha256'] for f,r in zip(frames,base))
    seen={r['sha256'] for r in base}
    seen.update(m['sha256'] for m in read('course_optional'))
    shared=set()
    rows,examples,special=[],[],[]
    source,candidates,accepted=Counter(),Counter(),Counter()
    capture_ids=set()
    root=OUT/'ray'
    for path in sorted(root.glob('captures-*/summary.json')):
        d=path.parent
        idx=int(d.name.split('-')[1])
        images=np.load(d/'frames.npy',mmap_mode='r')
        raw=json.loads((d/'manifest.json').read_text())
        source.update(json.loads(path.read_text())['counts'])
        assert len(raw)==len(images)
        for j,m in enumerate(raw):
            im=images[j]
            assert sha(im)==m['sha256']
            if m['sha256'] in seen:
                continue
            seen.add(m['sha256'])
            for t in m['targets']:
                if t['kind']=='trunk':
                    continue
                candidates[t['kind']]+=1
                if t['depth']<=32 and t['density']>=.20 and t['cells']>=10:
                    special.append((im,dict(t,id=m['id'],capture=m['capture'],left=m['left'])))
            boxes=select(m['targets'])
            if boxes is None or im.mean()<35:
                continue
            if not any(im[y:v,x:u].mean()>28 and im[y:v,x:u].std()>7
                       for x,y,u,v in boxes if u-x>=6 and v-y>=9):
                continue
            # Avoid nearly identical pairs from the overlap between the two crops.
            pair=(m['capture'],tuple(sorted((b[0]+round(m['left']*128/480),b[1]) for b in boxes)))
            if pair in shared:
                continue
            shared.add(pair)
            capture_ids.add(m['capture'])
            for t in m['targets']:
                if t['kind']=='trunk' and t['box'] in boxes:
                    accepted[t['raw']]+=1
            rows.append(dict(id=m['id'],boxes=boxes,split='train',group='ray',seed=-1000000-idx,
                             capture=m['capture'],source=str(d.relative_to(OUT).as_posix())+'/frames.npy',
                             frame=j,width=480,sha256=m['sha256'],biome=m['biome']))
            frames.append(im)
            examples.append((im,boxes,m['id']))
    assert len({r['sha256'] for r in base+rows})==len(frames)
    assert all(r['seed'] not in {11,23,47,83,149,211,307,401,503,607} for r in base+rows)
    folder=OUT/'trunk_expanded'
    folder.mkdir(exist_ok=True)
    np.save(folder/'frames.next.npy',np.stack(frames))
    (folder/'manifest.next.json').write_text(json.dumps(base+rows,indent=1))
    (folder/'frames.next.npy').replace(folder/'frames.npy')
    (folder/'manifest.next.json').replace(folder/'manifest.json')
    if examples:
        sheet('expanded_review',[(overlay(im,b),key) for im,b,key in examples[::max(1,len(examples)//48)][:48]])
    if special:
        sheet('special_review',[(overlay(im,[t['box']]),t['id']+' '+t['kind']) for im,t in special[:96]])
    (root/'special.json').write_text(json.dumps([r for _,r in special],indent=1))
    summary=dict(raw=source,ray_positive=len(rows),unique_captures=len(capture_ids),accepted=accepted,
                 special_candidates=candidates,special_review=len(special),
                 frames=Counter(m['split'] for m in base+rows),
                 train_boxes=sum(len(m['boxes']) for m in base+rows if m['split']=='train'))
    (folder/'summary.json').write_text(json.dumps(summary,indent=1))
    print(summary,flush=True)


if __name__=='__main__':build()
