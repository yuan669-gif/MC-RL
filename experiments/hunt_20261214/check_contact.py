"""Action-level replay; reference actions and subsequent images remain fixed."""
import json
from collections import Counter

import cv2
import numpy as np
from hunt_probe import HERE,guard
from train_native import digest
from first_contact import Contact,bank
from native_rgb import records,REPLAY
from train_native import TEST
from compare_resolution import overlaps,score
from course_hunt import hard

BASE = HERE/'native_128'


def main():
    import torch
    guard()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    totals = Counter()
    net,head,threshold = hard.fixed_model(hard.CHECKPOINT)
    for seed in TEST+REPLAY:
        for name,im,mask,_ in records(seed):
            if name=='empty':
                continue
            x,y,p,_,_ = score(net,head,im,'native128',threshold)
            if p>=threshold and overlaps(mask,x,y):
                totals['labeled_hit']+=1
                totals['bank_lost']+=int(bank(im,x,y))
    tiles,steer = [],[]
    for run in (1,2,3):
        folder = BASE/f'course_hunt_{run:02d}'
        for seed in json.loads((folder/'config.json').read_text())['new']:
            path = folder/str(seed)
            rows = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
            with np.load(path/'frames.npz') as z:
                frames = z['frames']
            tracker = Contact()
            cnt = Counter()
            for frame,r in zip(frames,rows):
                action = r['action']
                row,motion = tracker.adjust(frame,r,r['motion'])
                assert not motion.get('attack') or action=='attempt'
                if action=='attempt':
                    blocked = row['action']!='attempt'
                    if seed in (11,211,607) or (run==2 and seed==307):
                        totals['animal']+=1
                        totals['lost']+=int(blocked)
                        if blocked:
                            print('BLOCKED',run,seed,row['tick'],row['native_xy'],row.get('fleece'),row.get('bank'))
                    if (run,seed) in ((3,307),(2,401)):
                        totals['bank_attempt']+=1
                        totals['bank_blocked']+=int(blocked)
                cnt[row['action']]+=1
                if (run,seed)==(3,607) and 192<=row['tick']<=324:
                    tile = frame.copy()
                    pt = row.get('fleece')
                    if pt:
                        cv2.circle(tile,(round(pt['x']),round(pt['y'])),5,(255,192,0),2)
                    if 260<=row['tick']<=320:
                        steer.append([row['tick'],row['action'],round(float(motion['camera'][1])*4,2)])
                    cv2.putText(tile,str(row['tick']),(3,121),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
                    tiles.append(tile)
            if cnt['center_fleece'] or cnt['leave_bank']:
                print(run,seed,cnt['center_fleece'],cnt['leave_bank'])
    while len(tiles)%6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)])
    cv2.imwrite(str(BASE/'contact_replay.png'),grid[:,:,::-1])
    print(totals,steer)
    assert totals['labeled_hit']==390 and not totals['bank_lost'] and not totals['lost']
    assert totals['bank_attempt']==totals['bank_blocked']==6
    assert len(steer)==16 and all(a=='center_fleece' and dx<0 for _,a,dx in steer)
    result = dict(totals=dict(totals),steer=steer,hash=digest(HERE/'first_contact.py'))
    (BASE/'contact_check.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
