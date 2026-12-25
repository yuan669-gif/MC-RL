"""Collect prey-positive train frames from twoturtles COCO annotations (MIT)."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import io
import sys
import numpy as np
from PIL import Image,ImageDraw
import requests

OUT=Path(__file__).resolve().parent
REV='a692d651805beaa37972f673ce93f4ef4b8c6394'
BASE='https://hf-mirror.com/datasets/twoturtles/minecraft-mobs/resolve/'+REV+'/'
PREY=['cow','pig','sheep','chicken']


def collect(limit=None):
    dataset=json.loads((OUT/'coco.json').read_text())
    checks={r['path']:r for r in json.loads((OUT/'coco_images.json').read_text())}
    names={c['id']:c['name'] for c in dataset['categories']}
    targets=defaultdict(list)
    for row in dataset['annotations']:
        kind=names[row['category_id']]
        if kind in PREY:
            targets[row['image_id']].append((kind,row['bbox']))
    folder=OUT/'twoturtles_prey'
    folder.mkdir(exist_ok=True)
    for name in ['images/train','labels/train']:
        (folder/name).mkdir(parents=True,exist_ok=True)
    session=requests.Session()
    frames,meta,seen=[],[],set()
    errors=0
    for entry in dataset['images']:
        key=entry['id']
        if key not in targets:
            continue
        name='images/'+entry['file_name']
        row=checks[name]
        dst=folder/'images/train'/f'{key}.png'
        try:
            if dst.exists():
                data=dst.read_bytes()
            else:
                r=session.get(BASE+name,timeout=(10,25))
                r.raise_for_status()
                data=r.content
            if len(data)!=row['size'] or hashlib.sha256(data).hexdigest()!=row['lfs']['oid']:
                raise ValueError('checksum')
            im=Image.open(io.BytesIO(data)).convert('RGB')
            assert im.size==(entry['width'],entry['height'])
        except (requests.RequestException,ValueError) as exc:
            print(key,type(exc).__name__,str(exc)[:95],flush=True)
            errors+=1
            if errors>=5:
                break
            continue
        errors=0
        im=im.resize((128,128),Image.Resampling.BILINEAR)
        sha=hashlib.sha256(im.tobytes()).hexdigest()
        if sha in seen:
            continue
        seen.add(sha)
        labels=[]
        boxes=[]
        for kind,(x,y,w,h) in targets[key]:
            a,b,c,d=np.clip(np.array([x,y,x+w,y+h])/([entry['width'],entry['height']]*2),0,1)
            labels.append(f'{PREY.index(kind)} {(a+c)/2} {(b+d)/2} {c-a} {d-b}\n')
            box=np.rint(np.array([a,b,c,d])*128).astype(int).tolist()
            boxes.append(dict(kind=kind,box=box))
        if not dst.exists():
            dst.write_bytes(data)
        (folder/'labels/train'/f'{key}.txt').write_text(''.join(labels))
        frames.append(np.asarray(im))
        meta.append(dict(id=key,filename=name,sha256=sha,boxes=boxes,split='train'))
        if len(meta)%10==0:
            print('verified',len(meta),flush=True)
        if limit and len(meta)>=limit:
            break
    if not frames:
        raise RuntimeError('No verified frames')
    (folder/'classes.txt').write_text('\n'.join(PREY)+'\n')
    (folder/'manifest.json').write_text(json.dumps(meta,indent=1))
    np.save(folder/'frames.npy',np.stack(frames))
    print(len(meta),Counter(t['kind'] for r in meta for t in r['boxes']))


if __name__=='__main__':
    collect(int(sys.argv[1]) if len(sys.argv)>1 else None)
