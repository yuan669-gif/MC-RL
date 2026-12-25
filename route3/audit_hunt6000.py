"""Compare two 6000-tick batches. Stagnation is not evidence of a solid wall."""
from collections import Counter
import json
from pathlib import Path
import math
import sys

HERE=Path(__file__).resolve().parent

def audit(path):
    r=json.loads((path/'result.json').read_text())
    rows=[json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    h=[v for v in rows if v['phase']=='hunt']
    line=r.get('hunt_line') or {}
    def pos(v):
        return tuple(v['state'][k] for k in ('x','z'))
    slow=[]
    if h:
        for t in range(h[0]['tick'],h[-1]['tick']-198,200):
            sub=[v for v in h if t<=v['tick']<t+200]
            if not sub or sub[-1]['tick']-sub[0]['tick']<180:continue
            if max(math.dist(pos(sub[0]),pos(v)) for v in sub)>1.5:continue
            freq=Counter(v['macro'] for v in sub)
            slow.append(dict(t=t,pos=pos(sub[0]),actions=freq.most_common(5),
                seen=sum(bool((v.get('detail') or {}).get('target')) for v in sub),
                forward=sum(bool((v.get('detail') or {}).get('sent_forward')) for v in sub)))
    return dict(seed=r['seed'],ticks=r['ticks'],start=[rows[0]['state'][k] for k in ('x','y','z','yaw','pitch')],
        success={k:v['success'] for k,v in r['skills'].items()},times=r['times'],
        life=min(v['state']['life'] for v in rows),hunt_start=line.get('start'),
        radius=round(max((math.dist(pos(h[0]),pos(v)) for v in h),default=0),1),
        locks=sum(c[1]=='pursue' for c in line.get('changes',[])),
        attacks=sum(bool((v.get('detail') or {}).get('sent_attack')) for v in h if v['macro']!='clear_brush'),
        brush_swings=sum(v['swings'] for v in r.get('brush',[])),
        hits=line.get('hits',[]),slow=slow,actions=Counter(v['macro'] for v in h).most_common(8))

def main(old,new):
    dst=HERE/new
    data={}
    for seed in json.loads((dst/'config.json').read_text())['seeds']:
        if not (dst/str(seed)/'result.json').exists():continue
        a,b=[audit(HERE/folder/str(seed)) for folder in (old,new)]
        data[seed]=[a,b]
        print(seed,a['start']==b['start'],b['ticks'],b['times'],b['life'],b['hunt_start'],
              b['radius'],b['locks'],b['attacks'],len(b['hits']),len(b['slow']))
    for group in zip(*data.values()):
        print({k:sum(v['success'][k] for v in group) for k in ('explore','wood','craft','tools','hunt','eat')},
              'slow_windows',sum(len(v['slow']) for v in group))
    (dst/'hunt_audit.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':main(*sys.argv[1:])
