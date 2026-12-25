"""Convert only public train shards, on Windows, with a small Arrow batch size."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent / 'native_128' / 'external_mobs'
REV = 'be74c8480a9c67adcedf44facd58d556e34c08d3'
URL = 'https://huggingface.co/datasets/OlleOltorp/minecraft-mobs'
KINDS = ('cow', 'pig', 'sheep')
COLUMNS = ('image', 'clean_plate', 'objects', 'area', 'dimension', 'split',
           'spot_id', 'biome', 'time', 'aerial', 'underwater', 'file_name',
           'clean_placed_left', 'has_clean_plate', 'empty', 'image_id')


def decode(obj):
    """COCO compressed RLE uses signed 5-bit chunks and a lag-two delta."""
    seg = obj['segmentation']
    counts, n, shift = [], 0, 0
    for ch in seg['counts']:
        val = ord(ch) - 48
        assert 0 <= val < 64
        n |= (val & 31) << shift
        shift += 5
        if val & 32:
            continue
        if val & 16:
            n -= 1 << shift
        if len(counts) >= 3:
            n += counts[-2]
        assert n >= 0
        counts.append(n)
        n, shift = 0, 0
    assert shift == 0 and sum(counts) == np.prod(seg['size'])
    mask = np.repeat(np.arange(len(counts), dtype=np.uint8) % 2, counts).reshape(seg['size'], order='F')
    y, x = np.nonzero(mask)
    assert len(y) == obj['area']
    assert [x.min(), y.min(), np.ptp(x)+1, np.ptp(y)+1] == obj['bbox']
    return Image.fromarray(mask * 255)


def rgb(row, key):
    return Image.open(io.BytesIO(row[key]['bytes'])).convert('RGB')


def small(im, box):
    return np.array(im.crop(box).resize((128, 128), Image.Resampling.BOX))


def build(files):
    patches, clean, masks, info, backgrounds, bginfo = [], [], [], [], [], []
    stats, rejected = Counter(), Counter()
    rng = np.random.default_rng(1215)
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8, columns=list(COLUMNS), use_threads=False):
            for row in batch.to_pylist():
                assert row['split'] == 'train'
                stats['frames'] += 1
                if row['dimension'] != 'overworld' or row['aerial'] or row['underwater']:
                    continue
                if row['empty'] and not row['objects']:
                    bg = rgb(row, 'image')
                elif row['has_clean_plate'] and row['clean_placed_left'] == 0:
                    bg = rgb(row, 'clean_plate')
                else:
                    continue
                assert bg.size == (1280, 720)
                meta = {k: row[k] for k in ('image_id','file_name','spot_id','biome','time')}
                # Keep a mix of empty landscapes, including the backgrounds of non-target species.
                if row['time'] != 'night' and (row['empty'] or rng.random() < .38):
                    x0 = int(rng.integers(561))
                    backgrounds.append(small(bg, (x0,0,x0+720,720)))
                    bginfo.append(dict(meta, x0=x0))
                for obj in row['objects']:
                    kind = obj['category']
                    if kind not in KINDS:
                        continue
                    stats['candidate'] += 1
                    if (obj['iscrowd'] or obj['too_dark'] or obj['invisible'] or
                            obj['area'] < 180 or obj['truncated'] > .45 or obj['visibility'] < .35):
                        rejected['small_dark_hidden'] += 1
                        continue
                    mask = decode(obj)
                    im = rgb(row, 'image')
                    assert im.size == mask.size == bg.size
                    x,y,w,h = obj['bbox']
                    # Preserve aspect ratio. Use a tighter field of view for small animals.
                    side = 360 if obj['area'] < 650 else 720
                    left = int(np.clip(x+w/2-side/2,0,1280-side))
                    top = int(np.clip(y+h/2-side/2,0,720-side))
                    box = (left,top,left+side,top+side)
                    raw, plate = small(im,box), small(bg,box)
                    m = small(mask,box) >= 128
                    if m.sum() < 12:
                        rejected['tiny128'] += 1
                        continue
                    diff = np.abs(raw.astype(float)-plate).mean(2)
                    if np.median(diff[m]) < 10 or np.median(diff[m]) < np.median(diff[~m])+6:
                        rejected['ambiguous_pair'] += 1
                        continue
                    patches.append(raw)
                    clean.append(plate)
                    masks.append(m)
                    info.append(dict(meta, kind=kind, obj=obj['id'], box=box, pixels=int(m.sum()),
                                     contrast=float(np.median(diff[m])), bbox=obj['bbox']))
    print('Source',stats,'removed',rejected,'kept',Counter(r['kind'] for r in info),
          'backgrounds',len(bginfo),'spots',len({r['spot_id'] for r in info}),flush=True)
    assert len({(r['image_id'],r['obj']) for r in info}) == len(info)
    assert all(sum(r['kind'] == k for r in info) >= 10 for k in KINDS)
    assert len(backgrounds) > 30
    np.savez_compressed(OUT/'pairs.npz',pov=np.stack(patches),clean=np.stack(clean),
                        mask=np.stack(masks),species=np.array([r['kind'] for r in info]),
                        background=np.stack(backgrounds))
    hashes = {}
    for f in files:
        with f.open('rb') as stream:
            hashes[f.name] = hashlib.file_digest(stream,'sha256').hexdigest()
    manifest = dict(source=URL,revision=REV,author='OlleOltorp',license='CC BY-NC 4.0',
                    terms='https://creativecommons.org/licenses/by-nc/4.0/',split='train',
                    modifications='Square RGB crop and 128px resize, mask decoding, contrast filtering',
                    files=hashes,counts=stats,rejected=rejected,pairs=info,backgrounds=bginfo)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    sheet = Image.new('RGB',(6*128,6*150),'#182030')
    draw = ImageDraw.Draw(sheet)
    for j,k in enumerate(KINDS):
        ids = sorted([i for i,r in enumerate(info) if r['kind']==k],key=lambda i:info[i]['pixels'])
        for line,i in enumerate(np.array(ids)[np.linspace(0,len(ids)-1,6,dtype=int)]):
            x,y = j*256,line*150
            sheet.paste(Image.fromarray(patches[i]),(x,y))
            sheet.paste(Image.fromarray(clean[i]),(x+128,y))
            v,u = np.nonzero(masks[i])
            draw.rectangle((x+int(u.min())-1,y+int(v.min())-1,x+int(u.max())+1,y+int(v.max())+1),outline='yellow')
            draw.text((x+4,y+129),f"{k} #{i} {info[i]['pixels']}px   /   clean",fill='white')
    sheet.save(OUT/'pairs.png')


if __name__ == '__main__':
    build(sorted(OUT.glob('train-*-of-00035.parquet')))
