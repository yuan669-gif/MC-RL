"""Prepare train and validation only for the serial offline run. Do not transfer raw archives."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import json,hashlib,shutil

BASE=Path(__file__).resolve().parent
OUT=BASE/'pi2_batch01'
H=BASE.parent/'hunt_20261214/native_128'
SPEC={'wood03':['trunk'],'hunt06':['cow','pig','sheep','chicken','wolf','other'],
      'close01':['lava','pumpkin','coal_ore','cow','pig','sheep','chicken']}
COURSE={11,23,47,83,149,211,307,401,503,607}


def read(path):
    return json.loads(path.read_text())


def make():
    OUT.mkdir(exist_ok=True)
    owners={}
    parts=defaultdict(dict)
    def add(task,split,image,boxes,source,seed=None):
        if split=='test':return
        assert split in ('train','val') and seed not in COURSE
        assert image.shape==(128,128,3) and image.dtype==np.uint8
        key=hashlib.sha256(image.tobytes()).hexdigest()
        if owners.setdefault(key,split)!=split:
            raise ValueError('Image shared between training and validation: '+source)
        checked=[]
        for b,k in boxes:
            a,t,u,v=map(int,b)
            if not (0<=a<u<=128 and 0<=t<v<=128):
                raise ValueError((source,b))
            checked.append([a,t,u,v,SPEC[task].index(k)])
        rows=parts[task,split]
        if key not in rows:rows[key]=[image,[],source]
        for b in checked:
            if b not in rows[key][1]:rows[key][1].append(b)
    p=BASE/'trunk_expanded'
    for m,im in zip(read(p/'manifest.json'),np.load(p/'frames.npy',mmap_mode='r')):
        assert hashlib.sha256(im.tobytes()).hexdigest()==m['sha256']
        add('wood03',m['split'],im,[(b,'trunk') for b in m['boxes']],m['group'],m['seed'])
    for seed in range(58420,58428):
        p=BASE/'close01'/str(seed)
        split='train' if seed<58427 else 'val'
        assert read(p/'done.json')['split']==split
        with np.load(p/'samples.npz') as z:
            for im,b,k,red in zip(z['im'],z['box'],z['kind'],z['red']):
                tag=str(k)+('_flash' if red else '')
                add('close01',split,im,[(b,k)],tag,seed)
                if k in SPEC['hunt06']:
                    add('hunt06',split,im,[(b,k)],tag,seed)
                else:add('hunt06',split,im,[],'confuser',seed)
    for seed in range(9860,9869):
        split='train' if seed<9867 else 'val'
        with np.load(H/f'yolo_03_hunt/20261218_01/data/new/{seed}.npz') as z:
            assert set(z['frame_split'])=={'train' if split=='train' else 'cal'}
            labels=defaultdict(list)
            for i,b,k in zip(z['object_frame'],z['object_box'],z['object_species']):
                labels[int(i)].append((b,k))
            for i,im in enumerate(z['pov']):
                add('hunt06',split,im,labels[i],'legacy',seed)
    for seed in (9940,9941,9942):
        split='val' if seed==9942 else 'train'
        for im in np.load(H/f'hunt04/hard_v1/{seed}/empty.npz')['frames']:
            add('hunt06',split,im,[],'hard',seed)
            add('close01',split,im,[],'hard',seed)
    for stem,split in [('animals_visible_train','train'),('animals_val','val')]:
        arr=np.load(BASE/(stem+'.npz'))['im']
        for im,m in zip(arr,read(BASE/(stem+'.json'))):
            k=m['kind']
            if k=='horse':k='other'
            # Public examples label one animal. Ignore unmatched cells in these images.
            source='partial' if m['source']=='public' else 'local'
            add('hunt06',split,im,[(m['box'],k)],source,m.get('seed'))
    p=BASE/'twoturtles_prey'
    for im,m in zip(np.load(p/'frames.npy'),read(p/'manifest.json')):
        add('hunt06','train',im,[(t['box'],t['kind']) for t in m['boxes']],'coco')
    report={}
    for (task,split),rows in parts.items():
        values=list(rows.values())
        max_boxes=max(len(t[1]) for t in values)
        gt=np.full((len(rows),max_boxes,5),-1,dtype=np.int16)
        for i,(_,boxes,_) in enumerate(values):
            if boxes:gt[i,:len(boxes)]=boxes
        name=task+'_'+split
        np.savez_compressed(OUT/(name+'.npz'),im=np.stack([t[0] for t in values]),gt=gt,
                            group=np.array([t[2] for t in values]))
        report[name]=dict(n=len(rows),source=Counter(t[2] for t in values),
                          boxes=Counter(SPEC[task][b[4]] for _,boxes,_ in values for b in boxes))
        print(name,len(rows),report[name]['boxes'],flush=True)
    assert len(parts)==6
    (OUT/'data.json').write_text(json.dumps(dict(classes=SPEC,counts=report),indent=2))
    for path in [H/'yolo_02_prep/yolo02_model.py',H.parent/'tiny_yolo.py',
                 BASE.parent/'wood_yolo_01/trunk.py']:
        shutil.copyfile(path,OUT/path.name)


if __name__=='__main__':make()
