"""Extract target-level flash labels and background candidates. No online interaction."""
from pathlib import Path
from collections import Counter
import json, sys, hashlib
import numpy as np
from PIL import Image, ImageDraw
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
H=OUT.parent/'hunt_20261214'
sys.path.insert(0,str(H))
from prepare_mobs import decode, rgb, small, REV, URL, OUT as OLD
KINDS=('cow','pig','sheep','chicken','wolf','horse')
NEW={'train-00001-of-00035.parquet':'7c57e534bc9dda80513af9983c21e48dac7e3b9f649deda26d25934a4920ffb0'}


def sheet(name,rows,cols=8):
    page=Image.new('RGB',(cols*132,144*((len(rows)+cols-1)//cols)))
    pen=ImageDraw.Draw(page)
    for j,(im,tag) in enumerate(rows):
        x,y=132*(j%cols),144*(j//cols)
        page.paste(Image.fromarray(im),(x,y))
        pen.text((x,y+128),f'{j} {tag}',fill='white')
    page.save(OUT/(name+'.png'))


def public():
    import pyarrow.parquet as pq
    manifest=json.loads((OLD/'manifest.json').read_text())
    hashes={**manifest['files'],**NEW}
    for shard in json.loads((OUT/'shards.json').read_text()):
        key=Path(shard['path']).name
        if key.startswith('train-') and (OUT/key).is_file() and key not in hashes:
            hashes[key]=shard['lfs']['oid']
    assert manifest['revision']==REV
    targets,backgrounds=[],[]
    stats=Counter()
    for key,sha in hashes.items():
        path=(OLD if key in manifest['files'] else OUT)/key
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        cols=['objects','image_id','image','clean_plate','clean_placed_left','has_clean_plate',
              'split','biome','time','spot_id','pitch','underwater','aerial']
        for b in pq.ParquetFile(path).iter_batches(batch_size=8,columns=cols,use_threads=False):
            for r in b.to_pylist():
                assert r['split']=='train'
                stats['frames']+=1
                meta=dict(file=key, **{k:r[k] for k in ('image_id','biome','spot_id','time')})
                if (r['time']=='day' and r['has_clean_plate'] and r['clean_placed_left']==0
                        and not r['underwater'] and not r['aerial'] and abs(r['pitch'])<30):
                    f=small(rgb(r,'clean_plate'),(280,0,1000,720))
                    backgrounds.append((f,meta))
                im=None
                for o in r['objects']:
                    kind=o['category']
                    red='hurt_flash' in o['features']
                    if red:stats['flash_all']+=1
                    if kind not in KINDS:continue
                    if red:stats['flash_'+kind]+=1
                    if o['iscrowd'] or o['invisible'] or o['too_dark'] or o['area']<45:continue
                    mask=decode(o)
                    if im is None:im=rgb(r,'image')
                    x,y,w,h=o['bbox']
                    side=int(np.clip(max(w,h)*2.6,144,720))
                    l=int(np.clip(x+w/2-side/2,0,1280-side))
                    u=int(np.clip(y+h/2-side/2,0,720-side))
                    crop=(l,u,l+side,u+side)
                    f,m=small(im,crop),small(mask,crop)>=128
                    if m.sum()<15:continue
                    v,z=np.nonzero(m)
                    box=[int(z.min()),int(v.min()),int(z.max()+1),int(v.max()+1)]
                    rr,g,bb=f.astype('i2').transpose(2,0,1)
                    visible=int((m&(rr>g+55)&(rr>bb+55)&(rr>95)).sum())
                    targets.append((f,dict(meta,source='public',kind=kind,red=red,box=box,
                        crop=crop,object_id=o['id'],red_pixels=visible,area=int(m.sum()))))
        print(key,stats,flush=True)
    values=[p for p in targets if p[1]['red']]
    for i in range(0,len(values),96):
        sheet('flash_review'+(f'_{i}' if i else ''),[(im,m['kind']+' '+str(m['red_pixels'])) for im,m in values[i:i+96]])
    sheet('forest_review',[(f,m['biome'][:12]) for f,m in backgrounds if any(k in m['biome']
           for k in ('forest','taiga','jungle','grove','savanna','swamp'))][:144])
    np.savez_compressed(OUT/'backgrounds.npz',im=np.stack([f for f,_ in backgrounds]))
    (OUT/'backgrounds.json').write_text(json.dumps([m for _,m in backgrounds]))
    (OUT/'sources.json').write_text(json.dumps(dict(source=URL,revision=REV,author='OlleOltorp',
        license=manifest['license'],terms=manifest['terms'],split='train',files=hashes,
        changes='Square crop, resize and mask-derived xyxy coordinates at 128 px',counts=stats),indent=2))
    return targets


def save(split,items):
    meta=[m for _,m in items]
    path=OUT/('animals_'+split)
    np.savez_compressed(path.with_suffix('.npz'),im=np.stack([f for f,m in items]),
        **{k:np.array([r[k] for r in meta]) for k in ('kind','red','box','source')})
    path.with_suffix('.json').write_text(json.dumps(meta,indent=1))
    print(split,Counter((m['source'],m['red']) for m in meta))


def main():
    sets={'train':public(),'val':[],'test':[]}
    for seed,split in [(9910,'train'),(9911,'train'),(9912,'val'),(9913,'test')]:
        path=H/'native_128'/'hunt04'/str(seed)/'pairs.npz'
        with np.load(path) as z:
            for i,(im,kind,box,red) in enumerate(zip(z['im'],z['kind'],z['box'],z['red'])):
                sets[split].append((im,dict(source='local',seed=seed,index=i,kind=str(kind),
                    red=bool(red),box=box.tolist(),file=path.relative_to(ROOT).as_posix())))
    for split,items in sets.items():save(split,items)


if __name__=='__main__':main()
