"""Validate and compare the two serial ten-map tests without launching MineRL."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import review_course_hunt as audit
from hunt_search import background, FlashCheck
from wood_exploration import lava_pixels

OLD = HERE/'native_128/course_hunt_01'
OUT = HERE/'native_128/course_hunt_02'


def table(folder):
    with (folder/'summary.csv').open(newline='') as f:
        return {int(r['seed']):r for r in csv.DictReader(f)}


def main():
    cfg = json.loads((OUT/'config.json').read_text())
    ref = json.loads((OLD/'config.json').read_text())
    assert all(cfg[k]==ref[k] for k in ('budget','new','threshold','supplied_sword','training'))
    assert not cfg['training']
    assert all(cfg['files'][k]==v for k,v in ref['files'].items())
    audit.OUT = OUT
    audit.LOG = audit.ROOT/'logs/course_hunt_02.log'
    audit.vegetation = background
    audit.main()
    prev,now = table(OLD),table(OUT)
    reports,flashes,ground = [],[],[]
    for seed in cfg['new']:
        a,b = prev[seed],now[seed]
        path = OUT/str(seed)
        start = audit.review.trace(OLD/str(seed))[0]
        rows = audit.review.trace(path)
        same = all(start[k]==rows[0][k] for k in ('xyz','yaw','pitch'))
        with np.load(path/'frames.npz') as z:
            frames = z['frames']
        count = Counter()
        samples = []
        for i,(im,row) in enumerate(zip(frames,rows)):
            act = row['action']
            if row.get('roam'):
                count['roam']+=1
                count['walk']+=int(act=='explore')
            if row['reject'] in ('sand','dirt'):
                count[row['reject']]+=1
                if not samples or i-samples[-1]>10:
                    samples.append(i)
            if act=='flash_check':
                assert rows[i-1]['action']=='attempt' and not row['motion']
                low = ((im.reshape(64,2,64,2,3).sum((1,3))+2)//4).astype(np.uint8)
                assert lava_pixels(low)==row['flash_pixels']>=10
                check = FlashCheck()
                check.last_attempt = rows[i-1]['tick']
                probe = {}
                assert not check.hazard(low,row,row['tick'],probe) and probe['flash_pixels']>0
                count['flash']+=1
                assert i+1>=len(rows) or rows[i+1]['action']!='flash_check'
                flashes.extend((frames[j],seed,rows[j]) for j in range(i-1,min(i+4,len(rows))))
            count['retreat']+=int(act=='retreat')
        ground.extend((frames[j],seed,rows[j]) for j in samples[:6])
        reports.append(dict(seed=seed,same_start=same,old_meat=a['meat'],meat=b['meat'],
            old_attempts=a['attempts'],attempts=b['attempts'],old_radius=a['radius'],radius=b['radius'],
            **{k:count[k] for k in ('roam','walk','sand','dirt','flash','retreat')}))
    audit.panel(OUT/'flash.png',flashes,5)
    audit.panel(OUT/'ground.png',ground,6)
    with (OUT/'comparison.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=reports[0])
        writer.writeheader()
        writer.writerows(reports)
    success = sum(r['end']=='meat' for r in now.values())
    print('GATE',success,'>=',cfg['gate'],success>=cfg['gate'])


if __name__=='__main__':
    main()
