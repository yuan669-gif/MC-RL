"""Export train-only trunk detections and isolated auxiliary targets."""
from collections import Counter
from prepare import OUT, Image, ImageDraw, np, json, hashlib, sheet, save


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def check(box):
    x,y,u,v=box
    assert 0<=x<u<=128 and 0<=y<v<=128,box


def animals():
    seen=set()
    for part in ['val','test','train']:
        name='animals_'+part
        meta=read(name)
        frames=np.load(OUT/(name+'.npz'))['im']
        assert len(meta)==len(frames)
        digests=set()
        filtered=[]
        for im,m in zip(frames,meta):
            check(m['box'])
            digest=sha(im)
            assert digest not in seen
            digests.add(digest)
            if m['source']=='public' and m['red'] and m['red_pixels']<15:
                continue
            filtered.append((im,m))
        seen.update(digests)
        if part=='train':
            save('visible_train',filtered)
            print('flash',Counter((r['source'],r['kind']) for _,r in filtered if r['red']))
    return seen


def overlay(im,boxes):
    page=Image.fromarray(im)
    pen=ImageDraw.Draw(page)
    for x,y,r,b in boxes:
        check([x,y,r,b])
        pen.rectangle((x,y,r-1,b-1),outline='cyan')
    return np.asarray(page)


def trunks(seen):
    f=np.load(OUT/'backgrounds.npz')['im']
    ids=read('tree_index')
    sources=read('backgrounds')
    out=OUT/'trunk_public'
    for folder in ['images','labels']:
        (out/folder/'train').mkdir(exist_ok=True,parents=True)
    seen.update(r['sha256'] for r in read('../wood_yolo_02/manifest'))
    frames,rows,preview=[],[],[]
    for line in (OUT/'trunks.txt').read_text().splitlines():
        j,*coords=map(int,line.split())
        index=ids[j]
        im=f[index]
        key=f'public_{j:03d}'
        boxes=np.array(coords,int).reshape(-1,4).tolist()
        digest=sha(im)
        assert digest not in seen,key
        seen.add(digest)
        rendered=overlay(im,boxes)
        if boxes:
            preview.append((rendered,str(j)))
        rows.append(dict(sources[index],id=key,source='OlleOltorp/minecraft-mobs',frame=index,
                         seed=-1-int(sources[index]['spot_id']),
                         group='public',width=128,split='train',sha256=digest,boxes=boxes))
        frames.append(im)
        Image.fromarray(im).save(out/'images'/'train'/(key+'.png'))
        with (out/'labels'/'train'/(key+'.txt')).open('w') as stream:
            for x,y,r,b in boxes:
                stream.write(f'0 {(x+r)/256} {(y+b)/256} {(r-x)/128} {(b-y)/128}\n')
    (out/'manifest.json').write_text(json.dumps(rows,indent=1))
    np.save(out/'frames.npy',np.stack(frames))
    (out/'classes.txt').write_text('trunk\n')
    sheet('trunk_check',preview)
    print('trunk',len(rows),'positive',len(preview),'boxes',sum(len(m['boxes']) for m in rows))
    mixed=OUT/'trunk_mixed'
    mixed.mkdir(exist_ok=True)
    base=read('../wood_yolo_02/manifest')
    old=np.load(OUT.parent/'wood_yolo_02/frames.npy',mmap_mode='r')
    assert len(old)==len(base) and all(sha(im)==m['sha256'] for im,m in zip(old,base))
    np.save(mixed/'frames.npy',np.concatenate([old,np.stack(frames)]))
    (mixed/'manifest.json').write_text(json.dumps(base+rows,indent=1))


def course(seen):
    f=np.load(OUT/'course_frames.npy')
    sources=read('course_index')
    frames,rows,preview=[],[],[]
    for line in (OUT/'course.txt').read_text().splitlines():
        j,kind,*coords=line.split()
        j=int(j)
        im=f[j]
        digest=sha(im)
        if digest in seen:
            print('skip duplicate',j)
            continue
        seen.add(digest)
        box=list(map(int,coords))
        preview.append((overlay(im,[box]),str(j)+' '+kind))
        rows.append(dict(sources[j],id=j,sha256=digest,kind=kind,box=box,split='optional_train'))
        frames.append(im)
    (OUT/'course_optional.json').write_text(json.dumps(rows,indent=1))
    np.savez_compressed(OUT/'course_optional.npz',im=np.stack(frames),
        kind=np.array([r['kind'] for r in rows]),box=np.array([r['box'] for r in rows]))
    sheet('course_check',preview)
    print('optional',Counter(r['kind'] for r in rows))


if __name__=='__main__':
    hashes=animals()
    trunks(hashes)
    course(hashes)
