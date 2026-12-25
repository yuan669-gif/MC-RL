"""Offline, standard-observation trace audit. Run from the assignment root."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE/'native_128/field_01'
CFG = json.loads((OUT/'config.json').read_text())


def trace(path):
    return list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))


def static_aim(rows):
    """Diagnostic only. Count the longest nearly stationary camera-only interval."""
    best = (0,0)
    for i in range(len(rows)):
        start = np.asarray(rows[i]['xyz'])
        for j in range(i,len(rows)):
            r = rows[j]
            if r['action'] not in ('aim','align_body','wait'):
                break
            if any(r['motion'].get(k) for k in ('forward','back','left','right','jump')):
                break
            if np.linalg.norm(start-r['xyz'])>.12:
                break
            if j+1-i>best[1]-best[0]:
                best = (i,j+1)
    return best


def sheet(path,frames,rows,ids,name):
    if not ids:
        return
    cols = min(6,len(ids))
    image = Image.new('RGB',(cols*144,178*((len(ids)+cols-1)//cols)),'#162135')
    draw = ImageDraw.Draw(image)
    for j,i in enumerate(ids):
        x,y = j%cols*144,j//cols*178
        r = rows[i]
        image.paste(Image.fromarray(frames[i]).resize((144,144),0),(x,y))
        if r['seen']:
            u,v = r['native_xy']
            cx,cy = x+u*144/128,y+v*144/128
            draw.ellipse((cx-7,cy-7,cx+7,cy+7),outline='orange',width=2)
        draw.text((x+2,y+146),f"{r['tick']} {r['action']}",fill='white')
        label = f"{r['predicted']} {r['confidence']:.2f}" if r['seen'] else 'below cutoff'
        draw.text((x+2,y+160),label,fill='#ffbf60' if r['seen'] else '#aaaebc')
    image.save(path/(name+'.png'))


def check(seed):
    path = OUT/str(seed)
    result = json.loads((path/'result.json').read_text())
    assert result['seed']==seed and result['standard_only'] and not result['supplied_animal']
    assert not result['flat'] and result['supplied_sword'] and result['ticks']<=CFG['budget']
    rows = trace(path)
    with np.load(path/'frames.npz') as raw:
        frames = raw['frames']
        assert list(raw['ticks'])==[r['tick'] for r in rows]==list(range(0,result['ticks'],4))
    assert frames.shape==(len(rows),128,128,3)
    attempts = [i for i,r in enumerate(rows) if r['action']=='attempt']
    assert [i*4 for i in attempts]==result['attempts']
    assert all(rows[i]['seen'] and rows[i]['confirmed'] and rows[i]['ready'] for i in attempts)
    assert all(bool(r['motion'].get('attack'))==(r['action']=='attempt') for r in rows)
    assert all(b-a>=4 for a,b in zip(attempts,attempts[1:]))
    actions = Counter(r['action'] for r in rows)
    assert actions==result['actions']
    seen = [i for i,r in enumerate(rows) if r['seen']]
    assert len(seen)==result['seen'] and sum(r['confirmed'] for r in rows)==result['confirmed']
    candidates = []
    for i in sorted(seen,key=lambda i:-rows[i]['confidence']):
        if all(abs(i-j)>6 for j in candidates):
            candidates.append(i)
        if len(candidates)>=12:
            break
    overview = sorted(set(candidates+list(np.linspace(0,len(rows)-1,12,dtype=int))))
    sheet(path,frames,rows,overview,'overview')
    sheet(path,frames,rows,attempts,'attempts')
    sheet(path,frames,rows,seen,'detections')
    pos = np.array([r['xyz'] for r in rows])[:,[0,2]]
    span = float(np.linalg.norm(pos-pos[0],axis=1).max())
    begin,end = static_aim(rows)
    same = ''
    shift = ''
    if seed in CFG['old']:
        prior = trace(HERE/'field_01'/str(seed))[0]
        same = all(prior[k]==rows[0][k] for k in ['xyz','yaw','pitch'])
        shift = round(float(np.linalg.norm(pos[0]-np.asarray(prior['xyz'])[[0,2]])),2)
    return dict(seed=seed,group='repeat' if seed in CFG['old'] else 'new',
                same_spawn=same,end=result['end'],ticks=result['ticks'],life=result['life'],
                spawn_shift=shift,aim_start=begin*4,aim_ticks=min(end*4,result['ticks'])-begin*4,
                decisions=len(rows),seen=len(seen),confirmed=result['confirmed'],attempts=len(attempts),
                explore=actions['explore'],survey=actions['survey'],reacquire=actions['reacquire'],
                avoid=actions['avoid'],radius=round(span,1),meat=sum(result['meat'].values()),
                items=','.join(result['meat']))


if __name__=='__main__':
    for name,digest in CFG['files'].items():
        assert hashlib.sha256((HERE.parents[1]/name).read_bytes()).hexdigest()==digest
    seeds = list(map(int,sys.argv[1:])) or CFG['old']+CFG['new']
    reports = [check(s) for s in seeds]
    for r in reports:
        print(r)
    if not sys.argv[1:]:
        with (OUT/'summary.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=reports[0])
            writer.writeheader()
            writer.writerows(reports)
