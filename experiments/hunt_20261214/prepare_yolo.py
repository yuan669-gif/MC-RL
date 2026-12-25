"""Extract non-prey sprites from the two local training shards. Windows only."""
from collections import Counter
import hashlib
import json
import numpy as np
from PIL import Image,ImageDraw
from prepare_mobs import OUT as PUBLIC, decode, rgb, pq

OUT=PUBLIC.parent/'yolo_01'
OTHER={'horse','donkey','goat','fox','llama','skeleton','zombie','creeper','spider'}


def main():
    source=json.loads((PUBLIC/'manifest.json').read_text())
    ids,images,masks=[],[],[]
    counts=Counter()
    for name,expected in source['files'].items():
        path=PUBLIC/name
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
        file=pq.ParquetFile(path)
        for batch in file.iter_batches(batch_size=8,use_threads=False,
                columns=['image','objects','split','image_id','spot_id','dimension','underwater']):
            for row in batch.to_pylist():
                assert row['split']=='train'
                if row['dimension']!='overworld' or row['underwater']:
                    continue
                for obj in row['objects']:
                    kind=obj['category']
                    if kind!='wolf' and (kind not in OTHER or counts[kind]>=18):
                        continue
                    if (obj['iscrowd'] or obj['too_dark'] or obj['invisible'] or obj['area']<125
                            or obj['visibility']<.5 or obj['truncated']>.35):
                        continue
                    mask=decode(obj)
                    x,y,w,h=map(int,obj['bbox'])
                    if min(w,h)<7:
                        continue
                    box=x,y,x+w,y+h
                    scale=min(1,96/max(w,h))
                    size=(round(w*scale),round(h*scale))
                    crop=rgb(row,'image').crop(box).resize(size,Image.Resampling.BOX)
                    cut=np.asarray(mask.crop(box).resize(size,Image.Resampling.BOX))>=128
                    if cut.sum()<45:
                        continue
                    img=np.zeros((96,96,3),np.uint8)
                    m=np.zeros((96,96),bool)
                    img[:size[1],:size[0]]=np.asarray(crop)
                    m[:size[1],:size[0]]=cut
                    images.append(img)
                    masks.append(m)
                    counts[kind]+=1
                    ids.append(dict(image=row['image_id'],spot=row['spot_id'],obj=obj['id'],
                                    kind=kind,label='wolf' if kind=='wolf' else 'other'))
    OUT.mkdir(exist_ok=True)
    assert counts['wolf']>=10 and len(ids)==len({(r['image'],r['obj']) for r in ids})
    print('extracted',counts)
    np.savez_compressed(OUT/'nonprey.npz',pov=np.stack(images),mask=np.stack(masks),
                        species=np.array([r['label'] for r in ids]))
    (OUT/'nonprey.json').write_text(json.dumps(dict(
        source={k:source[k] for k in ('source','revision','author','license','terms','files')},
        use='train only; decoded visible mask, cropped and reduced for compositing',
        counts=dict(counts),records=ids),indent=2))
    examples=[j for j,r in enumerate(ids) if r['label']=='wolf'][:24]
    sheet=Image.new('RGB',(6*100,((len(examples)+5)//6)*100),'#243440')
    for i,j in enumerate(examples):
        sheet.paste(Image.fromarray(images[j]),(100*(i%6),100*(i//6)),Image.fromarray(masks[j]))
    sheet.save(OUT/'wolves.png')


if __name__=='__main__':
    main()
