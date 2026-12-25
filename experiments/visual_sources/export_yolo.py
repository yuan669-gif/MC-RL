"""Export a checked snapshot for Ultralytics. Run again after a data refresh."""
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parent


def export():
    src=ROOT/'trunk_expanded'
    rows=json.loads((src/'manifest.json').read_text())
    data=np.load(src/'frames.npy',mmap_mode='r')
    assert len(rows)==len(data)==len({m['sha256'] for m in rows})
    out=ROOT/'yolo_trunk'
    splits={s:[] for s in ('train','val','test')}
    for s in splits:
        for sub in ['images','labels']:
            (out/sub/s).mkdir(parents=True,exist_ok=True)
    for m,im in zip(rows,data):
        key=hashlib.sha256(im.tobytes()).hexdigest()
        assert key==m['sha256']
        s=m['split']
        path=out/'images'/s/(key+'.png')
        if not path.exists():
            Image.fromarray(im).save(path)
        assert np.array_equal(np.asarray(Image.open(path)),im)
        labels=[]
        for x,y,u,v in m['boxes']:
            assert 0<=x<u<=128 and 0<=y<v<=128
            labels.append(f'0 {(x+u)/256} {(y+v)/256} {(u-x)/128} {(v-y)/128}\n')
        (out/'labels'/s/(key+'.txt')).write_text(''.join(labels))
        splits[s].append('./images/'+s+'/'+key+'.png')
    for s,files in splits.items():
        (out/(s+'.txt')).write_text('\n'.join(files)+'\n')
    cfg=dict(path=out.as_posix(),names=['trunk'],**{s:s+'.txt' for s in splits})
    (out/'data.yaml').write_text(yaml.safe_dump(cfg),encoding='utf8')
    (out/'manifest.json').write_text(json.dumps(rows,indent=1))
    print({k:len(v) for k,v in splits.items()})


if __name__=='__main__':export()
