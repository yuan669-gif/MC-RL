"""Review pre-contact interventions and verify the post-hit and serial invariants."""
import csv
import json
import numpy as np
import review_target as audit

PREV = audit.OUT
OUT = PREV.with_name('course_hunt_04')


def main():
    audit.PREV = PREV
    audit.OUT = OUT
    audit.main()
    report,changes,banks = [],[],[]
    for seed in json.loads((OUT/'config.json').read_text())['new']:
        folder = OUT/str(seed)
        rows = audit.review.audit.review.trace(folder)
        with np.load(folder/'frames.npz') as f:
            frames = f['frames']
        entry = dict(seed=seed,associated=0,center=0,bank=0,veto=0)
        for im,row in zip(frames,rows):
            if 'fleece' in row:
                entry['associated']+=1
            if 'pre_action' not in row:
                continue
            assert row['action'] in ('center_fleece','leave_bank')
            assert row['pre_action'] not in ('flash_check','retreat','avoid','stop','equip','track_target')
            assert not row['motion'].get('attack')
            assert abs(row['motion']['camera'][1])<=7.5
            assert row['air']==300
            if row['action']=='center_fleece':
                entry['center']+=1
                assert row['pre_action']!='attempt'
                p = row['fleece']
                assert row['tick']-p['support']<=40
                changes.append((im,seed,dict(row,native_xy=[p['x'],p['y']],raw_score=1.,
                                           reject='',action='fleece')))
            else:
                entry['bank']+=1
                entry['veto']+=int(row['pre_action']=='attempt')
                assert row['bank']
                banks.append((im,seed,dict(row,action=row['pre_action'])))
        report.append(entry)
        print(entry)
    audit.review.audit.panel(OUT/'fleece.png',changes,7)
    audit.review.audit.panel(OUT/'banks.png',banks,7)
    with (OUT/'interventions.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)


if __name__=='__main__':
    main()
