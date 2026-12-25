"""Mine orange candidates from archived course footage and keep only reviewed regions."""
from prepare import ROOT, OUT, sheet, np, json
from finalize import sha,overlay,read
from collections import Counter


def candidates():
    frames,rows=[],[]
    seen={m['sha256'] for m in read('course_optional')}
    for seed in (47,307):
        for path in sorted((ROOT/'route3').rglob(f'{seed}/frames.npz')):
            with np.load(path) as z:
                ticks=z['ticks']
                images=z['frames'][:1200]
            if images.shape[1:]!=(128,128,3):
                continue
            v=images[:,::2,::2].astype(np.int16)
            r,g,b=v.transpose(3,0,1,2)
            count=((r>138)&(g>50)&(r>g+52)&(g>b+39)&(b<57)).sum((1,2))
            selected=[]
            for j in np.argsort(-count):
                if count[j]<12 or len(selected)>=6:
                    break
                if any(abs(int(j)-k)<9 for k in selected):
                    continue
                key=sha(images[j])
                if key in seen:
                    continue
                selected.append(int(j))
                seen.add(key)
                frames.append(images[j].copy())
                rows.append(dict(source=path.relative_to(ROOT).as_posix(),index=int(j),seed=seed,
                                 tick=int(ticks[j]),sha256=key))
    sheet('orange',[(im,str(r['seed'])+' '+str(r['tick'])) for im,r in zip(frames,rows)])
    index=OUT/'orange.json'
    if (OUT/'orange.txt').exists() and index.exists():
        assert rows==read('orange'), 'Source footage changed, recheck labels before rebuilding'
    index.write_text(json.dumps(rows,indent=1))
    print(len(rows),Counter(r['seed'] for r in rows))
    if (OUT/'orange.txt').exists():
        accepted,selected=[],[]
        for line in (OUT/'orange.txt').read_text().splitlines():
            j,kind,*box=line.split()
            j=int(j)
            accepted.append(dict(rows[j],kind=kind,box=list(map(int,box)),split='optional_train'))
            selected.append(frames[j])
        sheet('orange_check',[(overlay(im,[r['box']]),r['kind']) for im,r in zip(selected,accepted)])
        (OUT/'regions_optional.json').write_text(json.dumps(accepted,indent=1))
        np.savez_compressed(OUT/'regions_optional.npz',im=np.stack(selected),
                            box=np.array([m['box'] for m in accepted]),kind=np.array([m['kind'] for m in accepted]))
        print(Counter(r['kind'] for r in accepted))


if __name__=='__main__':candidates()
