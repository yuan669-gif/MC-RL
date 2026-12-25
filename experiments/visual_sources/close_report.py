"""Check the exported labels and make an upload-ready archive without any credentials."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED
import numpy as np
from PIL import Image,ImageDraw
from pack_close import HERE,CLASSES,SEEDS


def verify(folder):
    rows=json.loads((folder/'manifest.json').read_text())
    assert len(set(r['sha256'] for r in rows))==len(rows)
    assert all(SEEDS[r['seed']]==r['split'] for r in rows)
    keys={r['id'] for r in rows}
    assert len(keys)==len(rows)
    summary={}
    for s in ('train','val','test'):
        expected={r['id'] for r in rows if r['split']==s}
        listed=(folder/(s+'.txt')).read_text().splitlines()
        assert len(expected)==len(listed) and {Path(f).stem for f in listed}==expected
        summary[s]=dict(images=len(expected),seeds=sorted(set(r['seed'] for r in rows if r['split']==s)))
    counts=Counter()
    pairs=set()
    flash=set()
    for r in rows:
        im=folder/'images'/r['split']/(r['id']+'.png')
        lab=folder/'labels'/r['split']/(r['id']+'.txt')
        with Image.open(im) as frame:
            assert frame.size==(128,128) and hashlib.sha256(frame.tobytes()).hexdigest()==r['sha256']
        category,*coords=lab.read_text().split()
        assert CLASSES[int(category)]==r['kind']
        x,y,w,h=map(float,coords)
        assert np.allclose(128*np.array([x-w/2,y-h/2,x+w/2,y+h/2]),r['box'])
        counts[r['kind']+('_flash' if r['red'] else '')]+=1
        if r['kind'] in CLASSES[3:]:
            (flash if r['red'] else pairs).add((r['seed'],r['seq'],r['kind']))
    summary.update(counts=counts,images=len(rows),matched_flash_pairs=len(flash & pairs),
                   unpaired_flash=len(flash-pairs),unpaired_normal=len(pairs-flash))
    print(json.dumps(summary,indent=1))
    return rows,summary


def main():
    folder=HERE/'yolo_close'
    rows,summary=verify(folder)
    (folder/'report.json').write_text(json.dumps(summary,indent=1))
    preview=Image.new('RGB',(8*132,len(SEEDS)*146))
    draw=ImageDraw.Draw(preview)
    for j,seed in enumerate(SEEDS):
        for i,k in enumerate(['lava','lava','pumpkin','coal_ore','cow','pig','sheep','chicken']):
            subset=[r for r in rows if r['seed']==seed and r['kind']==k and (r['red'] or k in CLASSES[:3])]
            if not subset:continue
            r=subset[int(len(subset)*(.81 if i==1 else .19))]
            x,y=132*i,j*146
            im=folder/'images'/r['split']/(r['id']+'.png')
            with Image.open(im) as frame:
                preview.paste(frame,(x,y))
            a,b,c,d=r['box']
            draw.rectangle((x+a,y+b,x+c-1,y+d-1),outline='cyan')
            draw.text((x,y+128),str(seed)+' '+k,fill='white')
    preview.save(HERE/'close_review.png')
    archive=HERE/'pi2_close.zip'
    with ZipFile(archive,'w',compression=ZIP_STORED) as z:
        z.write(HERE/'pi2_gpu.slurm','pi2_gpu.slurm')
        for file in ['data.yaml','train.txt','val.txt','test.txt','manifest.json','report.json','counts.json']:
            z.write(folder/file,'yolo_close/'+file)
        for r in rows:
            for name,ext in [('images','.png'),('labels','.txt')]:
                path=folder/name/r['split']/(r['id']+ext)
                z.write(path,path.relative_to(HERE))
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==2*len(rows)+8
    with archive.open('rb') as fp:
        digest=hashlib.file_digest(fp,'sha256').hexdigest()
    (HERE/'pi2_close.sha256').write_text(digest+'  pi2_close.zip\n')


if __name__=='__main__':main()
