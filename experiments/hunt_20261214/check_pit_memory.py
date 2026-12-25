"""Replay completed 360-degree scans. Stop at heading choice, before trajectory divergence."""
import json

from review_scan import OUT as FOUR, Relocate, state, low
import numpy as np
import math
from hunt_search import angle

OUT = FOUR.with_name('course_hunt_05')


def replay(rows, images, index, remember):
    scan = Relocate()
    scan.reset()
    start = index+3
    for row in rows[:start]:
        x,_,z = row['xyz']
        if not scan.visited or math.dist((x,z),scan.visited[-1])>=4:
            scan.visited.append((x,z))
    src=rows[index]
    if remember:
        x,_,z=src['xyz']
        scan.failed.append(((x,z),src['yaw']))
    for j in range(start,start+12):
        scan.step(low(images[j]),state(rows[j]),{})
    return round(scan.heading,2) if scan.heading is not None else None


def main():
    results={}
    for seed in (47,307):
        path=OUT/str(seed)
        rows=[json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
        with np.load(path/'frames.npz') as f:
            frames=f['frames']
        trials=[]
        for i,row in enumerate(rows):
            if not row.get('pit_start') or i+15>len(rows):
                continue
            if not all(r.get('roam') and r['action']=='survey' for r in rows[i+3:i+14]):
                continue
            old=replay(rows,frames,i,False)
            new=replay(rows,frames,i,True)
            trials.append(dict(tick=row['tick'],blocked=round(row['yaw'],2),old=old,new=new,
                               repeated=old is not None and abs(angle(old-row['yaw']))<30,
                               changed=new is not None and abs(angle(new-row['yaw']))>=54))
        results[seed]=trials
        print(seed,trials)
    (OUT/'pit_memory.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
