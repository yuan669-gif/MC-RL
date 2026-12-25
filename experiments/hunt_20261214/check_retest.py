"""Replay checks before serial field tests. No training or game processes."""
from collections import Counter
import json
import numpy as np
import torch
import cv2
from course_retest import BASE, ROOT, HERE, SearchHunter, field, guard, score, old, background
from hunt_search import FlashCheck, Relocate, lava_pixels
from native_rgb import records, REPLAY
from train_native import TEST
from compare_resolution import overlaps
from edge_samples import scenes,edge


def main():
    guard()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    agent = SearchHunter()
    stats = Counter()
    for seed in TEST+REPLAY+edge.TEST:
        if seed in edge.TEST:
            source = [('empty',im,None,b) for im,b in zip(*scenes((seed,)))]
        else:
            source = records(seed)
        for name,im,mask,_ in source:
            x,y,p,_,_ = score(agent.rgb,agent.head,im,'native128',agent.cutoff)
            if p<agent.cutoff:
                continue
            reject = background(im,x,y)
            if name!='empty' and overlaps(mask,x,y):
                stats['hit']+=1
                stats['lost']+=int(bool(reject))
                if reject:
                    print('LOST',seed,name,reject,x,y,im[y,x],round(p,3))
            if seed in edge.TEST:
                stats['fp']+=1
                stats['fp_kept']+=int(not reject)
    print('LABELS',stats,flush=True)
    for seed in old.EVAL_SEEDS:
        path = old.OUT/str(seed)
        rows = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
        with np.load(path/'frames.npz') as z:
            frames = z['frames']
        for im,r in zip(frames,rows):
            if r['action']=='attempt':
                reject = background(im,*r['native_xy'])
                stats['blocked' if seed in (23,401) else 'other_blocked']+=int(bool(reject))
            if r['action']=='retreat':
                h = FlashCheck()
                h.last_attempt = r['tick']-4
                probe = {}
                low = cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
                assert h.hazard(low,r,r['tick'],probe) is None and probe['flash_pixels']==r['lava_pixels']
                assert h.hazard(low,r,r['tick']+4,{})=='back'
                stats['defer']+=1
        if seed==149:
            # Smoke test the real choose() path through the switch to relocation.
            for im,r in zip(frames[:70],rows):
                loc = dict(zip(('xpos','ypos','zpos'),r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
                obs = dict(pov=im,location_stats=loc,inventory={'wooden_sword':1},
                           equipped_items={'mainhand':{'type':'wooden_sword'}})
                row,_ = agent.choose(obs,r['tick'])
                stats['roam']+=int(row.get('roam',False))
    for run in ('wood_eval_seeds_10','wood_safe_explore_1'):
        with np.load(ROOT/'diagnostics'/run/'307/frames.npz') as z:
            for im in z['frames']:
                if lava_pixels(im)>=10:
                    h = FlashCheck()
                    h.last_attempt = 0
                    assert h.hazard(im,{'air':300},4,{})=='back'
                    stats['lava']+=1
    walk = Relocate()
    s = dict(x=0.,z=0.,yaw=0.,pitch=8.)
    for tick in range(144,220,4):
        walk.watch(tick,s,63,.10)
        row,motion = walk.step(np.full((64,64,3),[60,100,40],np.uint8),s,{})
        s['yaw']+=float(motion['camera'][1])*4
        if motion['forward']:
            stats['walk']+=1
            s['z']+=.7
    walk.watch(220,s,64,.9)
    print('CHECK',stats,flush=True)
    assert not walk.active and stats['walk']>0 and stats['roam']>0
    assert stats['hit']==390 and stats['lost']==0 and stats['fp_kept']<=79
    assert stats['blocked']==3 and stats['other_blocked']==0
    assert stats['lava']==12 and stats['defer']==2
    output = dict(hash=field.digest(HERE/'hunt_search.py'),passed=True,stats=dict(stats))
    (BASE/'search_check.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
