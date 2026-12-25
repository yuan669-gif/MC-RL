"""Windows offline conversion of completed MineRL scenes to a portable YOLO dataset."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import yaml

HERE=Path(__file__).resolve().parent
CLASSES=['lava','pumpkin','coal_ore','cow','pig','sheep','chicken']
SEEDS={s:('train' if s<58427 else 'val' if s==58427 else 'test') for s in range(58420,58430)}


def build(smoke=False):
    source=HERE/('close_smoke' if smoke else 'close01')
    folder=HERE/('check_export' if smoke else 'yolo_close')
    seen=set()
    rows=[]
    counts={s:Counter() for s in ('train','val','test')}
    splits={s:[] for s in counts}
    for s in counts:
        for name in ['images','labels']:
            (folder/name/s).mkdir(exist_ok=True,parents=True)
    for seed,s in SEEDS.items():
        parent=source/str(seed)
        if not (parent/'done.json').exists():
            if smoke and seed!=58420:continue
            raise RuntimeError('Incomplete scene '+str(seed))
        info=json.loads((parent/'done.json').read_text())
        assert info['seed']==seed and info['split']==s
        with np.load(parent/'samples.npz',allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        assert len({len(a) for a in data.values()})==1 and len(data['im'])==sum(info['counts'].values())
        for j,im in enumerate(data['im']):
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            kind=str(data['kind'][j])
            red=bool(data['red'][j])
            assert not red or kind in CLASSES[3:]
            a,b,c,d=map(int,data['box'][j])
            assert 0<=a<c<=128 and 0<=b<d<=128 and im.shape==(128,128,3)
            y,x=np.where(data['mask'][j])
            assert (int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)==(a,b,c,d)
            key=f'{seed}_{j:04d}'
            line=f'{CLASSES.index(kind)} {(a+c)/256} {(b+d)/256} {(c-a)/128} {(d-b)/128}\n'
            image=folder/'images'/s/(key+'.png')
            Image.fromarray(im).save(image)
            (folder/'labels'/s/(key+'.txt')).write_text(line)
            splits[s].append('./images/'+s+'/'+image.name)
            counts[s][kind+('_flash' if red else '')]+=1
            rows.append(dict(id=key,seed=seed,split=s,seq=int(data['seq'][j]),kind=kind,red=red,
                             tick=int(data['tick'][j]),box=[a,b,c,d],sha256=digest,
                             planned_horizontal_distance=float(data['d'][j])))
    if not smoke:
        for count in counts.values():
            for k in CLASSES:
                assert count[k]>0,k
    for split,items in splits.items():
        (folder/(split+'.txt')).write_text(''.join(k+'\n' for k in items))
    cfg=dict(names=CLASSES,**{s:s+'.txt' for s in counts})
    (folder/'data.yaml').write_text(yaml.safe_dump(cfg))
    (folder/'manifest.json').write_text(json.dumps(rows,indent=1))
    (folder/'counts.json').write_text(json.dumps(counts,indent=1))
    print(len(rows),counts)


if __name__=='__main__':build('--smoke' in sys.argv)
