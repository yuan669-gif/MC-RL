"""Manual visible-trunk annotations in 128px coordinates. No labels inferred from the policy."""
from samples import *
from hashlib import sha256
from collections import Counter
VAL={8522,9130,9220,33804,33706,9414}
TEST={33901,33902,33903,33904,33905,33906,9231,9415}
COURSE={11,23,47,83,149,211,307,401,503,607}
SKIP={'c0','c20','c46','e4','e7','e30','e35','e53','b37','a30','a31','a51','a54','g30','g31','g32','g44','g46','g47','g52','d51','d52','d53','d54','d56','d57'}
def main():
    labels={}
    for line in Path('labels.txt').read_text().splitlines():
        key,*xy=line.split()
        boxes=np.array(xy,int).reshape(-1,4)
        assert key not in labels and (boxes>=0).all() and (boxes<=128).all()
        assert ((boxes[:,2:]-boxes[:,:2])>0).all()
        labels[key]=boxes.tolist()
    ims=[];rows=[];hashes={};seen=set();preview=[]
    for name,data in pages():
        for j,(f,(seed,source,index)) in enumerate(data):
            key=name+str(j)
            assert seed not in COURSE
            if key in SKIP or (name=='f' and key not in labels):continue
            boxes=labels.get(key,[])
            if boxes:seen.add(key)
            group='test' if seed in TEST else 'val' if seed in VAL else 'train'
            image=Image.fromarray(f).resize((128,128),Image.Resampling.BILINEAR)
            digest=sha256(image.tobytes()).hexdigest()
            if digest in hashes:continue
            hashes[digest]=group
            rows.append(dict(id=key,seed=seed,source=source,frame=index,width=f.shape[1],split=group,boxes=boxes,sha256=digest))
            ims.append(np.array(image))
            if boxes:
                for box in boxes:ImageDraw.Draw(image).rectangle(box,outline='yellow')
                preview.append((np.array(image),(key,)))
    assert set(labels)==seen
    draw(preview[::3],'review')
    for split in ('train','val','test'):
        r=[x for x in rows if x['split']==split]
        print(split,len(set(x['seed'] for x in r)),len(r),'positive',sum(bool(x['boxes']) for x in r),'boxes',sum(len(x['boxes']) for x in r),'native128',sum(x['width']==128 for x in r))
    Path('manifest.json').write_text(json.dumps(rows,indent=1))
    np.save('frames.npy',np.stack(ims))
if __name__=='__main__':main()
