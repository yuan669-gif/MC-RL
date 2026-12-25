"""Reproduce native scores one frame at a time. No fitting or threshold search."""
import csv
import json
from collections import Counter
import cv2
import torch
from PIL import Image,ImageDraw
from train_native import RUN,ROOT128,MODEL,TEST,REPLAY,digest,guard,load_native,load_split
from native_rgb import records
from compare_resolution import score,overlaps


def main():
    guard()
    cv2.setNumThreads(1)
    info = json.loads((RUN/'config.json').read_text())
    history = list(map(json.loads,(RUN/'history.jsonl').read_text().splitlines()))
    assert [r['epoch'] for r in history]==list(range(1,info['epochs']+1))
    pick = json.loads((RUN/'selection.json').read_text())
    for name,metric in [('detector','detection_score'),('species','species_score')]:
        row = max(history,key=lambda r:r[metric])
        assert row['epoch']==pick[name]['epoch'] and row[metric]==pick[name]['score']
    ids = sum(info['splits'].values(),[])
    assert len(set(ids))==len(ids) and digest(MODEL)==info['source']
    for seed,h in info['source_hashes'].items():
        assert digest(ROOT128/f'{seed}.npz')==h
    (old,t0,_,_),old_cls = load_split(MODEL)
    visual,cls,t = load_native(RUN/'candidate.pt')
    a = visual.alpha
    assert t==pick['detector']['threshold'] and a==pick['detector']['alpha']
    with (RUN/'frames.csv').open() as f:
        reference = {(int(r['seed']),int(r['index'])):r for r in csv.DictReader(f)}
    out = ROOT128/'audit_01'
    out.mkdir(exist_ok=True)
    frames,fp = [],[]
    for seed in TEST+REPLAY:
        for i,(kind,im,mask,group) in enumerate(records(seed)):
            ref = reference[seed,i]
            assert kind==ref['truth'] and group==ref['group']
            for label,net,head,exponent,cut in [('original',old,old_cls,.5,t0),
                    ('calibration_only',old,old_cls,a,t),('fixed',visual,cls,.5,t0),
                    ('selected',visual,cls,a,t)]:
                net.alpha = exponent
                x,y,s,pred,pos = score(net,head,im,'native128',cut)
                hit = overlaps(mask,x,y)
                if label in ('original','selected'):
                    assert abs(float(ref[label+'_score'])-s)<1e-4
                    assert ref[label+'_pass']==str(s>=cut) and ref[label+'_hit']==str(hit)
                    assert ref[label+'_kind']==pred
                if label=='selected' and kind=='empty' and s>=cut:
                    fp.append((seed,i,im,x,y,s,pred))
                frames.append(dict(seed=seed,index=i,mode=label,truth=kind,group=group,
                                   x=x,y=y,kind=pred,score=s,covered=any(overlaps(mask,*z) for z in pos),
                                   accepted=s>=cut,localized=hit and s>=cut,typed=hit and s>=cut and pred==kind))
    assert len(frames)==4*len(reference)
    with (out/'replay.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=frames[0])
        w.writeheader()
        w.writerows(frames)
    sheet = Image.new('RGB',(5*150,((len(fp)+4)//5)*176),'#182030')
    draw = ImageDraw.Draw(sheet)
    for j,(seed,i,im,x,y,s,pred) in enumerate(fp):
        u,v = j%5*150,j//5*176
        sheet.paste(Image.fromarray(im).resize((150,150),0),(u,v))
        xx,yy = u+x*150/128,v+y*150/128
        draw.ellipse((xx-7,yy-7,xx+7,yy+7),outline='orange',width=2)
        draw.text((u+1,v+152),f'{seed} #{i} {pred} {s:.2f}',fill='white')
    sheet.save(out/'background.png')
    for label in ['original','calibration_only','fixed','selected']:
        rows = [r for r in frames if r['seed'] in TEST and r['mode']==label]
        print(label,Counter(r['group'] for r in rows if r['typed'] or r['truth']=='empty' and r['accepted']))
    print('MATCH',len(reference))


if __name__=='__main__':
    main()
