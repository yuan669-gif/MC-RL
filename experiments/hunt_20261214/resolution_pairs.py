"""Build common labels from pre/post RGB differences, without detector outputs."""
import numpy as np
import cv2
from PIL import Image, ImageDraw
from collect_resolution import OUT, SEEDS


def difference(before,im,after):
    n = len(im)
    a,b,c = [x.astype(np.int16) for x in (before,im,after)]
    changed = np.minimum(abs(b-a).max(2),abs(b-c).max(2))
    raw = (changed>=18)&(abs(a-c).max(2)<=10)
    labels,ids,stats,centers = cv2.connectedComponentsWithStats(raw.astype(np.uint8))
    choices = [j for j in range(1,labels) if stats[j,4]>=3 and
               .21*n<=centers[j,1]<=.77*n and .15*n<=centers[j,0]<=.85*n]
    if not choices:
        return np.zeros((n,n),bool)
    j = max(choices,key=lambda k:stats[k,4])
    x,y,w,h,area = stats[j]
    margin = n//32
    mask = np.zeros((n,n),bool)
    sl = np.s_[max(0,y-margin):y+h+margin,max(0,x-margin):x+w+margin]
    mask[sl] = raw[sl]
    return mask


def read_pairs(seed):
    def read(n):
        with np.load(OUT/f'{seed}_{n}.npz') as d:
            return {key:d[key] for key in d.files}
    lo,hi = read(64),read(128)
    for key in ('pose','species'):
        np.testing.assert_array_equal(lo[key],hi[key])
    assert len(lo['empty'])==len(hi['empty'])==36
    rows = []
    for group in ('images','empty'):
        for j,(a,b) in enumerate(zip(lo[group],hi[group])):
            assert a.shape==(64,64,3) and b.shape==(128,128,3)
            small = cv2.resize(b,(64,64),interpolation=cv2.INTER_AREA)
            mae = float(abs(a.astype(float)-small).mean())
            mask = np.zeros((128,128),bool)
            area64 = 0
            offset = -1.
            if group=='images':
                distance = float(lo['pose'][j,3])
                species = str(lo['species'][j])
                band = 'far' if distance>=5 else 'near'
                m = difference(lo['before'][j],a,lo['after'][j])
                mask = difference(hi['before'][j],b,hi['after'][j])
                area64 = int(m.sum())
                if mask.any() and m.any():
                    offset = float(np.linalg.norm((np.argwhere(mask).mean(0)+.5)/2-
                                                  (np.argwhere(m).mean(0)+.5)))
            else:
                species,band,distance = 'empty','empty',0.
            meta = dict(seed=seed,index=j,species=species,band=band,distance=distance,mae=mae,
                        area64=area64,area128=int(mask.sum()),offset=offset)
            rows.append((meta,a,b,mask))
    return rows


def sheet(seed,rows):
    out = Image.new('RGB',(6*208,6*125),'#172036')
    d = ImageDraw.Draw(out)
    for i,(meta,a,b,mask) in enumerate(rows[:36]):
        x,y = i%6*208,i//6*125
        for j,im in enumerate((a,b)):
            out.paste(Image.fromarray(im).resize((103,103),0),(x+104*j,y))
        if mask.any():
            v,u = np.where(mask)
            d.rectangle((x+104+u.min()*103/128,y+v.min()*103/128,
                         x+104+(u.max()+1)*103/128,y+(v.max()+1)*103/128),outline='cyan')
        label = f"{i} {meta['species']} {meta['distance']:.1f}m  {meta['area64']}/{meta['area128']} px"
        d.text((x,y+105),label,fill='white')
    out.save(OUT/f'pairs_{seed}.png')


if __name__=='__main__':
    for seed in SEEDS:
        if not all((OUT/f'{seed}_{n}.npz').exists() for n in (64,128)):
            continue
        rows = read_pairs(seed)
        sheet(seed,rows)
        print(seed,'max RGB difference',max(r[0]['mae'] for r in rows),
              'check',[(r[0]['index'],r[0]['area64'],r[0]['area128'],round(r[0]['offset'],2))
                       for r in rows[:36] if not 0<=r[0]['offset']<2 or r[0]['area128']<8])
