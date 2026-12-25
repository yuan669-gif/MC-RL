"""Turn Airicraft visible block hits into train-only 128px crops and region labels."""
from collections import Counter,defaultdict
import gzip,io,json,hashlib,sys
import pyarrow.parquet as pq
from prepare import OUT,Image,np,sheet
from finalize import overlay,sha
from download import RAY_REV

LOGS={x+'_log' for x in ('oak','birch','spruce','jungle','acacia','dark_oak')}
SPECIAL={'pumpkin','carved_pumpkin','lava','magma_block','melon'}


def convert(data,left):
    groups=defaultdict(list)
    for kind,c in data:
        x=c['x']-left
        if not 0<=x<480:
            continue
        if kind in LOGS:
            key=(kind,c['blockX'],c['blockZ'])
        elif kind in SPECIAL:
            key=(kind,) if kind=='lava' else (kind,c['blockX'],c['blockY'],c['blockZ'])
        else:
            continue
        groups[key].append((x,c['y'],c['depth']))
    labels=[]
    for key,cells in groups.items():
        x,y,d=np.asarray(cells).T
        lo,top=x.min(),y.min()
        w,h=x.max()+8-lo,y.max()+8-top
        density=len(x)*64/(w*h)
        if len(x)<5 or (key[0] in LOGS and (w<16 or h<24 or density<.31)):
            continue
        box=np.rint(np.array([lo,top,lo+w,top+h])*128/480).astype(int).tolist()
        labels.append(dict(kind='trunk' if key[0] in LOGS else key[0],raw=key[0],box=box,
                           cells=len(x),density=round(density,3),depth=round(float(np.median(d)),2)))
    return labels


def run(index):
    name=f'captures-{index:03d}.parquet'
    path=OUT/name
    src=next(v for v in json.loads((OUT/'rays.json').read_text()) if v['path']=='data/'+name)
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==src['lfs']['oid']
    out=OUT/'ray'/path.stem
    out.mkdir(parents=True,exist_ok=True)
    rows,frames,seen,preview=[],[],set(),[]
    counts,raw=Counter(),Counter()
    columns=['frame_png','labels_gz','capture_id','biome','lighting','mean_luminance']
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8,columns=columns,use_threads=False):
        for r in batch.to_pylist():
            counts['captures']+=1
            doc=json.loads(gzip.decompress(r['labels_gz']))
            assert (doc['imageWidth'],doc['imageHeight'],doc['stridePx'])==(854,480,8)
            data=[(c['blockId'].split(':')[-1],c) for c in doc['cells'] if c.get('blockId')]
            kinds={k for k,c in data}
            raw.update(kinds)
            if r['lighting']!='natural' or r['mean_luminance']<22:
                continue
            if any(k.endswith(('_wood','_log','_stem')) and k not in LOGS for k in kinds):
                continue
            im=Image.open(io.BytesIO(r['frame_png'])).convert('RGB')
            assert im.size==(854,480)
            for left in ([0,368] if kinds&(LOGS|SPECIAL) else [184]):
                labels=convert(data,left)
                if not labels and (kinds&(LOGS|SPECIAL) or counts['background']>=60):
                    continue
                frame=np.asarray(im.crop((left,0,left+480,480)).resize((128,128),Image.Resampling.BILINEAR))
                key=sha(frame)
                if key in seen or frame.mean()<20:
                    continue
                seen.add(key)
                boxes=[m['box'] for m in labels if m['kind']=='trunk']
                if not labels:
                    counts['background']+=1
                counts.update(m['kind'] for m in labels)
                if boxes:
                    counts['with_trunk']+=1
                ident=f'ray_{index:03d}_{len(rows):04d}'
                if labels and (len(preview)<40 or any(m['kind']!='trunk' for m in labels)):
                    preview.append((overlay(frame,[m['box'] for m in labels]),str(len(rows))+' '+labels[0]['raw']))
                rows.append(dict(id=ident,capture=r['capture_id'],biome=r['biome'],left=left,sha256=key,
                                 split='train',boxes=boxes,targets=labels))
                frames.append(frame)
        if counts['captures']%200==0:
            print(name,counts,flush=True)
    if preview:
        sheet(str(out.relative_to(OUT)/'review'),preview[:96])
    (out/'manifest.json').write_text(json.dumps(rows,indent=1))
    np.save(out/'frames.npy',np.stack(frames) if frames else np.empty((0,128,128,3),dtype=np.uint8))
    summary=dict(source='shinohararin/minecraft-raytrace',license='MIT',revision=RAY_REV,file=name,
                 sha256=src['lfs']['oid'],counts=counts,frames=len(frames),raw_capture_counts=raw)
    (out/'summary.json').write_text(json.dumps(summary,indent=1))
    print(name,counts,len(rows),flush=True)


if __name__=='__main__':
    for v in sys.argv[1:]:
        run(int(v))
