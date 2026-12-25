"""Fixed recorded attempts only. Do not infer counterfactual meat acquisition."""
from pathlib import Path
import csv,json
import numpy as np
from feedback_hunt import appearance,MissMemory,suppress

BASE=Path(__file__).resolve().parent/'native_128'

def review(run):
    out=BASE/('course_hunt_'+run)
    report=[]
    for seed in json.loads((out/'config.json').read_text())['seeds']:
        folder=out/str(seed)
        rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
        if not any(r['action']=='attempt' for r in rows):
            continue
        frames=np.load(folder/'frames.npz')['frames']
        memory=MissMemory()
        pending={}
        last=-100
        for r in rows:
            t=r['tick']
            if 'feedback' in r:
                item,pos,sig=pending.pop(r['attempt_tick'])
                item['observed']=r['feedback']
                if not item['skip']:
                    memory.record(t,pos,sig,r['feedback'])
                    if r['feedback']=='flash':
                        last=t
            if r['action']!='attempt':
                continue
            sig=appearance(frames[t//4],r['target']['box'])
            pos=r['xyz'][::2]
            skip=t-last>48 and suppress(memory,t,pos,sig,r['target'])
            item=dict(seed=seed,tick=t,blue=round(sig[0],2),skip=int(skip),observed='interrupted')
            pending[t]=(item,pos,sig)
            report.append(item)
    with (out/'memory_review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    print(run,len(report),'skips',[(i['seed'],i['tick'],i['observed']) for i in report if i['skip']])

if __name__=='__main__':
    review('06')
    review('07')
