"""Replay stored observations, not a simulated outcome."""
import json
from collections import Counter
import numpy as np
from course_guarded import prev, GuardedHunter, guard, config, pit, verify, MIN_VERIFY
from decision_review import frames


def main():
    guard()
    cfg=config()
    hunter=GuardedHunter()
    counts=Counter()
    for meta,im,xy in frames():
        score=verify(hunter.rgb,im,xy)
        accept=score>=MIN_VERIFY and not pit(im)
        counts[meta['review'],accept]+=1
    print(counts,flush=True)
    assert not any(counts[k,False] for k in ('sheep','cow','pig'))
    assert counts['background',False]>=11
    for seed in (23,47,401,607):
        path=prev.OUT/str(seed)
        rows=list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
        agent=GuardedHunter()
        with np.load(path/'frames.npz') as z:
            images=z['frames']
        events=Counter()
        for im,r in zip(images,rows):
            loc=dict(zip(('xpos','ypos','zpos'),r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
            obs=dict(pov=im,location_stats=loc,inventory={'wooden_sword':1},
                     life_stats={'life':r['life'],'air':r['air']},
                     equipped_items={'mainhand':{'type':r['hand']}})
            out,motion=agent.choose(obs,r['tick'])
            json.dumps(out)
            assert bool(motion.get('attack'))==(out['action']=='attempt')
            if out['action']=='attempt':
                assert out['verifier']>=MIN_VERIFY
            if out.get('pit_start'):
                events['pit']+=1
            if out.get('resume_scan'):
                events['resume']+=1
            events[out['action']]+=1
        print(seed,events,flush=True)
        if seed==23:
            assert events['resume']>0
        elif seed in (47,401):
            assert events['pit']>0
        else:
            assert events['center_fleece']>0


if __name__=='__main__':
    main()
