"""Manually reviewed *attack frames*, not hits or an unbiased map sample."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent/'native_128'
OUT = BASE/'decision_review'


def label(run,seed,t):
    # Visible animal near the aim region, including partial occlusion.
    # Do not infer identity or successful damage from these labels.
    if (run,seed,t) in [(2,503,460),(4,607,788)]:
        return 'unclear'
    if seed in (11,211):
        return 'pig'
    if seed==607:
        return 'sheep'
    if seed==307 and run in (2,4):
        return 'cow'
    return 'background'


def frames():
    for run in range(1,5):
        root = BASE/f'course_hunt_{run:02d}'
        for seed in json.loads((root/'config.json').read_text())['new']:
            path = root/str(seed)
            results = json.loads((path/'result.json').read_text())
            assert results['standard_only'] and results['threshold']==.45
            if not results['attempts']:
                continue
            rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
            with np.load(path/'frames.npz') as z:
                assert list(z['ticks'])==[r['tick'] for r in rows]
                images=z['frames']
            for t in results['attempts']:
                i=t//4
                row=rows[i]
                assert row['action']=='attempt' and row['motion']['attack'] and row['confirmed']
                recent=rows[max(0,i-2):i]
                data=dict(run=run,seed=seed,tick=t,review=label(run,seed,t),kind=row['predicted'],
                          score=row['raw_score'],align=row['alignment'],attack=row['attack_score'],
                          far=row['far'],joint=any(r['ready'] and r['seen'] for r in recent),
                          same=any(r['ready'] and r['seen'] and r['predicted']==row['predicted'] for r in recent))
                yield data,images[i],row['native_xy']


def compare(rows):
    groups={'animal':[r for r in rows if r['review'] not in ('background','unclear')],
            'background':[r for r in rows if r['review']=='background']}
    summary={}
    for group,data in groups.items():
        summary[group]=dict(n=len(data),predicted=dict(Counter(r['kind'] for r in data)),
            correct_kind=sum(r['kind']==r['review'] for r in data),
            score_median=median(r['score'] for r in data),attack_median=median(r['attack'] for r in data),
            joint=sum(r['joint'] for r in data),same=sum(r['same'] for r in data),
            kept={str(t):sum(r['score']>=t for r in data) for t in (.45,.50,.55,.60,.65,.70,.75,.80,.85,.90)})
    summary['labels']={s:dict(Counter(r['kind'] for r in rows if r['review']==s))
                       for s in ('cow','pig','sheep','background','unclear')}
    return summary


def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for j,(data,im,(cx,cy)) in enumerate(frames()):
        if j%50==0:
            sheet=Image.new('RGB',(1320,775),'#15212e')
            draw=ImageDraw.Draw(sheet)
        rows.append(dict(id=j+1,**data))
        x,y=j%10*132,(j%50)//10*155
        sheet.paste(Image.fromarray(im),(x,y))
        draw.ellipse((x+cx-5,y+cy-5,x+cx+5,y+cy+5),outline='#22f9eb')
        color={'background':'#ffc160','unclear':'#aaaebb'}.get(data['review'],'white')
        draw.text((x+2,y+130),f"{j+1} R{data['run']} {data['seed']} t{data['tick']}",fill=color)
        if j%50==49:
            sheet.save(OUT/f'frames{j-49}.png')
    assert len(rows)==100
    with (OUT/'attempts.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report=compare(rows)
    print(report)
    (OUT/'review.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
