"""Offline association on the previous ten maps. No environment or model updates."""
import json
import numpy as np
import cv2
from hunt_probe import HERE, guard
from train_native import digest
from follow_target import TargetMemory

BASE = HERE/'native_128'
OLD = BASE/'course_hunt_02'


def main():
    guard()
    cv2.setNumThreads(1)
    report = {}
    tiles = []
    for seed in json.loads((OLD/'config.json').read_text())['new']:
        path = OLD/str(seed)
        rows = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
        with np.load(path/'frames.npz') as f:
            frames = f['frames']
        memory = TargetMemory()
        hits,tracked = [],[]
        for im,row in zip(frames,rows):
            original = row['action']
            row,motion = memory.adjust(im,row,row['motion'])
            # The recorded next frame reflects the action actually taken.
            if original=='attempt' and row['action']!='attempt':
                memory.record(im,dict(row,action=original))
            if 'flash_gain' in row:
                hits.append(row['tick'])
            assert not motion.get('attack') or original=='attempt'
            if original in ('flash_check','avoid','retreat','stop'):
                assert original==row['action']
            if 'target' in row:
                info = row['target']
                tracked.append(row['tick'])
                if seed in (307,607):
                    tile = im.copy()
                    xy = (int(info['x']),int(info['y']))
                    cv2.circle(tile,xy,5,(255,195,0),2)
                    cv2.putText(tile,str(seed)+' '+str(row['tick']),(2,121),
                                cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1)
                    tiles.append(tile)
                    print(seed,row['tick'],info['look'],xy,info['area'],row['action'])
        report[seed] = dict(hits=hits,tracked=tracked)
        print('REPLAY',seed,hits,len(tracked))
    assert not report[401]['hits'] and not report[503]['hits']
    assert all(t in report[307]['hits'] for t in (924,952,1016))
    assert all(t in report[607]['hits'] for t in (680,1120))
    assert 688 in report[607]['tracked']
    assert 1136 in report[607]['tracked'] and not any(t>=1144 for t in report[607]['tracked'])
    while len(tiles)%8:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)])
    cv2.imwrite(str(BASE/'target_replay.png'),grid[:,:,::-1])
    (BASE/'target_check.json').write_text(json.dumps(dict(maps=report,
        hash=digest(HERE/'follow_target.py')),indent=2))


if __name__=='__main__':
    main()
