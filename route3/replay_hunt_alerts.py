"""Offline replay of search vetoes from a completed batch. No Minecraft or updates."""
from pathlib import Path
import json, math, sys, collections
import numpy as np
import run_open_scan
from open_scan import controller


def location(r):
    return r['state']['x'],r['state']['z']


def turn_loop(rows):
    # Two distinct alternating headings, same spot, eight ticks per cycle.
    start=0
    best=[]
    for i,r in enumerate(rows):
        def angle(a,b):
            return abs((a['state']['yaw']-b['state']['yaw']+180)%360-180)
        if i and (r['tick']-rows[i-1]['tick']!=4 or abs(angle(rows[i-1],r)-30)>1):
            start=i
        if i-start>=2 and angle(r,rows[i-2])>1:start=i-1
        if math.dist(location(rows[start]),location(r))>.12:start=i
        if i-start>=7 and i-start+1>len(best):best=rows[start:i+1]
    return best


def replay(folder):
    cfg=json.loads((folder/'config.json').read_text())
    Day=controller()
    import torch
    from run_wood_navigation import guard
    guard()
    torch.set_num_threads(1)
    bot=Day()
    bot.phase='hunt'
    output=[]
    for seed in cfg['seeds']:
        root=folder/str(seed)
        with (root/'trace.jsonl').open() as f:
            h=[r for r in map(json.loads,f) if r['phase']=='hunt']
        if not h:continue
        loop=turn_loop(h)
        result=dict(seed=seed,rows=len(h),loop=None,examples=[])
        if loop:
            result['loop']=dict(first=loop[0]['tick'],last=loop[-1]['tick'],
              ticks=loop[-1]['tick']-loop[0]['tick'],yaw=[x['state']['yaw'] for x in loop[:2]],
              actions=dict(collections.Counter(r['macro'] for r in loop)),
              alarms=sum(bool(r['detail'].get('wolf_boxes')) for r in loop))
        sample=[r for r in (loop or h) if r['detail'].get('wolf_boxes')]
        with np.load(root/'frames.npz') as z:
            frames=z['frames']
            lookup={int(t):i for i,t in enumerate(z['ticks'])}
        if sample:
            for i in sorted(set((0,len(sample)//2,len(sample)-1))):
                r=sample[i]
                t=r['tick']
                im=frames[lookup[t]]
                bot.signals.begin(t,im)
                hunter=bot.h
                hunter.horse=[]
                hunter.blocked=[]
                hunter.check.wolves=[]
                hunter.now=t
                hunter.s=r['state']
                hunter.xyz=tuple(r['state'][k] for k in 'xyz')
                hunter.pitch=r['state']['pitch']
                hunter.horses=hunter.rejected=hunter.cross_reject=hunter.skipped=0
                hunter.detect(im)
                alarms=[{k:d.get(k) for k in ['kind','box','wolf','wolf_raw','crop_wolf','wolf_guard','obj','score']} for d in hunter.check.wolves]
                result['examples'].append(dict(tick=t,alarms=alarms))
        print(seed,result['loop'],[(x['tick'],[(d['kind'],round(d['wolf'],2),round(d['crop_wolf'],2),d['wolf_guard']) for d in x['alarms']]) for x in result['examples']],flush=True)
        output.append(result)
    (folder/'hunt_replay.json').write_text(json.dumps(output,indent=2))

if __name__=='__main__':
    path=Path(sys.argv[1])
    sys.argv=sys.argv[:1]
    replay(path)
