"""Stage user-exported Roboflow YOLO detection ZIPs for review, never extract arbitrary paths."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw
import yaml

OUT=Path(__file__).resolve().parent
LOGS={k+'_log' for k in ('acacia','birch','dark_oak','jungle','oak','spruce')}


def stage(path,root=OUT):
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    output=root/('review_'+digest[:12])
    rows,frames,known=[],[],set()
    with ZipFile(path) as z:
        names=set(z.namelist())
        def read(name,limit):
            if z.getinfo(name).file_size>limit:
                raise ValueError('Oversize entry '+name)
            return z.read(name)
        configs=[s for s in names if PurePosixPath(s).name=='data.yaml']
        if len(configs)!=1:
            raise ValueError('Expected one YOLO data.yaml')
        cfg=yaml.safe_load(read(configs[0],100000))
        cats=cfg['names']
        if isinstance(cats,dict):
            cats={int(k):v for k,v in cats.items()}
        else:
            cats=dict(enumerate(cats))
        for name in sorted(names):
            p=PurePosixPath(name)
            if p.suffix.lower() not in ('.png','.jpg','.jpeg') or p.parent.parts[-2:]!=('train','images'):
                continue
            label=str(p.parent.parent/'labels'/p.with_suffix('.txt').name)
            if label not in names:
                continue
            targets=[]
            for line in read(label,1000000).decode('utf-8-sig').splitlines():
                if not line.strip():
                    continue
                cls,*coords=line.split()
                if len(coords)!=4:
                    raise ValueError('Expected YOLO detection xywh in '+label)
                raw=cats[int(cls)].lower().strip().replace(' ','_').replace('-','_')
                if raw not in LOGS|{'pumpkin','lava','magma_block','melon'}:
                    continue
                x,y,w,h=map(float,coords)
                if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                    raise ValueError('Invalid box in '+label)
                box=np.clip(np.rint(128*np.array([x-w/2,y-h/2,x+w/2,y+h/2])),0,128).astype(int)
                if min(box[2:]-box[:2])<2:
                    continue
                targets.append(dict(raw=raw,kind='trunk' if raw in LOGS else raw,box=box.tolist()))
            if not targets:
                continue
            with Image.open(io.BytesIO(read(name,16000000))) as im:
                if im.width*im.height>16000000:
                    raise ValueError('Oversize image')
                frame=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR))
            key=hashlib.sha256(frame.tobytes()).hexdigest()
            if key in known:
                continue
            known.add(key)
            rows.append(dict(file=name,sha256=key,targets=targets))
            frames.append(frame)
    if not rows:
        raise ValueError('No matching labels under train/images and train/labels')
    output.mkdir(exist_ok=True)
    np.save(output/'frames.npy',np.stack(frames))
    counts=Counter(t['kind'] for r in rows for t in r['targets'])
    (output/'candidates.json').write_text(json.dumps(dict(sha256=digest,classes=cats,
       source=cfg.get('roboflow'),counts=counts,rows=rows),indent=1),encoding='utf8')
    for start in range(0,len(rows),64):
        page=Image.new('RGB',(1056,1152))
        pen=ImageDraw.Draw(page)
        for i,im in enumerate(frames[start:start+64]):
            x,y=132*(i%8),144*(i//8)
            page.paste(Image.fromarray(im),(x,y))
            for t in rows[start+i]['targets']:
                a,b,c,d=t['box']
                color={'lava':'red','pumpkin':'yellow','trunk':'cyan'}.get(t['kind'],'white')
                pen.rectangle((x+a,y+b,x+c-1,y+d-1),outline=color)
            pen.text((x,y+128),str(start+i),fill='white')
        page.save(output/f'page_{start:04d}.png')
    print(output,len(rows),counts)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('zip',type=Path,nargs='+')
    for zip_path in parser.parse_args().zip:
        stage(zip_path)
