"""Reuse the serial and observation audit, then check actual post-flash actions."""
import csv
import json

import numpy as np
from PIL import Image,ImageDraw
import review_retest as review

OUT = review.HERE/'native_128/course_hunt_03'
PREV = review.HERE/'native_128/course_hunt_02'


def main():
    review.OUT,review.OLD = OUT,PREV
    review.audit.ROOT = review.HERE.parents[1]
    review.audit.LOG = review.audit.ROOT/'logs'/(OUT.name+'.log')
    review.audit.OUT = OUT
    review.audit.vegetation = review.background
    cfg = json.loads((OUT/'config.json').read_text())
    ref = json.loads((PREV/'config.json').read_text())
    assert all(cfg[k]==ref[k] for k in ('budget','new','threshold','supplied_sword','training','gate'))
    assert not cfg['training'] and all(cfg['files'][k]==v for k,v in ref['files'].items())
    review.audit.main()
    prev,now = review.table(PREV),review.table(OUT)
    records,tiles,pairs = [],[],[]
    for seed,r in now.items():
        rows = review.audit.review.trace(OUT/str(seed))
        start = review.audit.review.trace(PREV/str(seed))[0]
        shift = np.linalg.norm((np.array(start['xyz'])-rows[0]['xyz'])[[0,2]])
        with np.load(OUT/str(seed)/'frames.npz') as f:
            frames = f['frames']
        hits,tracked,adjusted,cancelled,held = [],[],[],[],[]
        for i,(im,row) in enumerate(zip(frames,rows)):
            t = row['tick']
            if 'flash_gain' in row:
                assert any(q['action']=='attempt' for q in rows[max(0,i-2):i])
                hits.append(t)
            if row['action']=='attempt':
                pairs.extend((frames[j],seed,rows[j]) for j in range(i,min(i+2,len(frames))))
            if row['action']=='flash_check':
                assert not row['motion']
                held.append(t)
            if row['action']=='track_target':
                assert 'target' in row and 'original_action' in row
                assert not row['motion'].get('attack')
                assert row['original_action'] not in ('avoid','retreat','flash_check','stop')
                assert max(abs(x) for x in row['motion']['camera'])<=7.5
                adjusted.append(t)
                if row['original_action']=='attempt':
                    cancelled.append(t)
            if 'target' in row:
                target = row['target']
                assert 0<=target['age']<=48 and t-target['age'] in hits
                tracked.append(t)
                tile = Image.new('RGB',(132,151),'#132435')
                tile.paste(Image.fromarray(im),(0,0))
                draw = ImageDraw.Draw(tile)
                x,y = target['x'],target['y']
                draw.ellipse((x-5,y-5,x+5,y+5),outline='#ffc52b',width=2)
                draw.text((2,130),f"{seed} {t} {target['look']}",fill='white')
                tiles.append(tile)
        records.append(dict(seed=seed,shift=round(float(shift),1),old_meat=prev[seed]['meat'],
                     meat=r['meat'],old_attempts=prev[seed]['attempts'],attempts=r['attempts'],
                     flash_times=' '.join(map(str,hits)),tracked=len(tracked),adjusted=len(adjusted),
                     cancelled=len(cancelled),held=len(held),retreat=sum(q['action']=='retreat' for q in rows)))
    if tiles:
        image = Image.new('RGB',(8*132,151*((len(tiles)+7)//8)),'#132435')
        for i,tile in enumerate(tiles):
            image.paste(tile,(132*(i%8),151*(i//8)))
        image.save(OUT/'targets.png')
    review.audit.panel(OUT/'pairs.png',pairs,6)
    with (OUT/'comparison.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print('GATE',sum(r['end']=='meat' for r in now.values())>=cfg['gate'])


if __name__=='__main__':
    main()
