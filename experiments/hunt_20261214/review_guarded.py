"""Fifth-round, post-exit verification of provenance, actions and per-map interventions."""
import csv
import json
import numpy as np
import review_target as previous
from review_course_hunt import panel
from review_field_native import trace

ROOT=previous.OUT.parent
OUT=ROOT/'course_hunt_05'
OLD=ROOT/'course_hunt_04'


def stationary(rows):
    p = np.array([r['xyz'] for r in rows])[:,[0,2]]
    longest=0
    for i in range(len(rows)):
        dist = np.linalg.norm(p[i:]-p[i],axis=1)
        stops = np.flatnonzero(dist>.15)
        length = int(stops[0]) if len(stops) else len(dist)
        longest=max(longest,length)
    return longest


def main():
    previous.PREV=OLD
    previous.OUT=OUT
    previous.main()
    cfg=json.loads((OUT/'config.json').read_text())
    reports=[]
    negatives=[]
    pits=[]
    for seed in cfg['new']:
        rows=trace(OUT/str(seed))
        old=trace(OLD/str(seed))
        with np.load(OUT/str(seed)/'frames.npz') as z:
            frames=z['frames']
        item=dict(seed=seed,resumed=0,dim=0,pit=0,rejected=0,attack_blocked=0,allowed=0,
                  old_static_decisions=stationary(old),static_decisions=stationary(rows),
                  old_min_y=round(min(r['xyz'][1] for r in old),1),min_y=round(min(r['xyz'][1] for r in rows),1))
        for im,r in zip(frames,rows):
            act=r['action']
            if r.get('resume_scan'):
                assert r.get('bank') and r['pre_action']!='attempt'
                item['resumed']+=1
            if r.get('dim_region'):
                assert 'fleece' not in r
                item['dim']+=1
            if act=='attempt':
                assert r['verifier']>=cfg['verify_attack']
                item['allowed']+=1
            if act in ('reject_attack','pit_turn'):
                assert r['guard_pre'] not in ('avoid','retreat','equip','flash_check','stop')
                assert not r['motion'].get('forward') and not r['motion'].get('attack')
                assert abs(r['motion']['camera'][1])<=7.5
                if r['guard_pre']=='attempt':
                    item['attack_blocked']+=1
                    negatives.append((im,seed,r))
                if act=='reject_attack':
                    assert r['verifier']<cfg['verify_attack']
                    item['rejected']+=1
                if r.get('pit_start'):
                    item['pit']+=1
                    pits.append((im,seed,r))
        print(item)
        reports.append(item)
    panel(OUT/'refused.png',negatives,6)
    panel(OUT/'pits.png',pits,6)
    with (OUT/'interventions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=reports[0])
        writer.writeheader()
        writer.writerows(reports)


if __name__=='__main__':
    main()
