"""Local difference masks plus isolated public instances. No course map used for training."""
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from tiny_yolo import CLASSES

BASE = Path(__file__).resolve().parent/'native_128'
OUT = BASE/'yolo_01'
FIT = (9010,9011,9012,9210,9211,9212)
CAL = (9020,9220)
TEST = (9030,9031,9230,9231)
PUBLIC = BASE/'external_mobs/pairs.npz'
EXTRA = OUT/'nonprey.npz'


def source(seed):
    return (BASE/'edges_01' if seed>=9200 else BASE)/f'{seed}.npz'


def box(mask):
    y,x=np.where(mask)
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def local(seeds):
    for seed in seeds:
        with np.load(source(seed)) as z:
            if seed>=9200:
                for im,band in zip(z['pov'],z['band']):
                    yield im,None,-1,seed,str(band)
            else:
                for im,m,name,band in zip(z['pov'],z['mask'],z['species'],z['group']):
                    assert m.any()==(name!='empty')
                    yield im,m if m.any() else None,CLASSES.index(str(name)) if m.any() else -1,seed,str(band)


class SceneSampler:
    def __init__(self):
        self.backgrounds=[]
        self.raw=[[] for _ in range(3)]
        self.sprites=[[] for _ in CLASSES]
        for im,m,k,seed,band in local(FIT):
            if k<0:
                self.backgrounds.append(im)
            else:
                self.raw[k].append((im,box(m)))
                self.add(im,m,k)
        for path in (PUBLIC,EXTRA):
            with np.load(path) as z:
                if path==PUBLIC:
                    self.backgrounds.extend(z['background'])
                # Use only explicitly masked animals. Unlabeled neighbors in
                # the original public image must not become negative examples.
                for im,m,name in zip(z['pov'],z['mask'],z['species']):
                    self.add(im,m,CLASSES.index(str(name)))
        assert all(self.sprites)

    def add(self,im,m,k):
        x,y,u,v=box(m)
        if min(u-x,v-y)>=4 and m.sum()>=.18*(u-x)*(v-y):
            self.sprites[k].append((im[y:v,x:u].copy(),m[y:v,x:u].astype(np.uint8)))

    def sample(self,rng):
        def pick(pool):
            return pool[int(rng.integers(len(pool)))]
        items=[]
        if rng.random()<.30:
            k=int(rng.integers(3))
            im,b=pick(self.raw[k])
            x,y,u,v=b
            dx=int(rng.integers(max(-x,-30),min(128-u,30)+1))
            dy=int(rng.integers(max(-y,-25),min(128-v,25)+1))
            im=cv2.warpAffine(im,np.float32([[1,0,dx],[0,1,dy]]),(128,128),borderMode=cv2.BORDER_REPLICATE)
            items.append([x+dx,y+dy,u+dx,v+dy,k])
        else:
            im=pick(self.backgrounds).copy()
            count=int(rng.choice(4,p=[.24,.34,.29,.13]))
            for j in range(count):
                k=int(rng.choice(5,p=[.23,.23,.24,.16,.14]))
                rgb,mask=pick(self.sprites[k])
                size=float(np.exp(rng.uniform(np.log(7),np.log(62))))
                factor=np.clip(size/max(mask.shape),.12,3.)
                w,h=[max(4,round(z*factor)) for z in mask.shape[::-1]]
                for _ in range(15):
                    x=int(rng.integers(1,128-w))
                    y=int(rng.integers(max(1,26-h//2),min(128-h,105-h//2)))
                    if all(u+2<x or a>x+w+2 or v+2<y or b>y+h+2 for a,b,u,v,_ in items):
                        break
                else:
                    continue
                patch=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_NEAREST)
                m=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)>0
                if m.sum()<8:
                    continue
                if k==2 and rng.random()<.32:
                    # Dark fleece augmentation. Keep non-neutral face and feet.
                    wool=(np.ptp(patch,axis=2)<22)&(patch.min(2)>90)
                    patch[wool]=(patch[wool]*rng.uniform(.08,.35)).astype(np.uint8)
                im[y:y+h,x:x+w][m]=patch[m]
                a,b,u,v=box(m)
                items.append([a+x,b+y,u+x,v+y,k])
        if rng.random()<.5:
            im=im[:,::-1]
            items=[[128-u,b,128-a,v,k] for a,b,u,v,k in items]
        image=cv2.convertScaleAbs(im,alpha=rng.uniform(.72,1.18),beta=rng.uniform(-4,5))
        return image,items

    def batch(self,rng,n):
        images,labels=zip(*(self.sample(rng) for _ in range(n)))
        return np.stack(images),labels


def preview(sampler,seed):
    from PIL import Image,ImageDraw
    rng=np.random.default_rng(seed)
    out=Image.new('RGB',(8*130,6*148),'#182435')
    draw=ImageDraw.Draw(out)
    seen=Counter()
    for i in range(48):
        im,labels=sampler.sample(rng)
        x,y=i%8*130,i//8*148
        out.paste(Image.fromarray(im),(x,y))
        for a,b,u,v,k in labels:
            draw.rectangle((x+a,y+b,x+u-1,y+v-1),outline='#62f5d0' if k<3 else '#ffab56')
            seen[CLASSES[k]]+=1
        draw.text((x,y+128),' '.join(CLASSES[k] for *_,k in labels),fill='white')
    out.save(OUT/'preview.png')
    return seen
