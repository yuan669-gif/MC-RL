"""Count, without imputing unlogged ticks, what is available to a manager."""
from pathlib import Path
from collections import Counter
import json

here=Path(__file__).resolve().parent
data=here.parent/'DATA'
root=here.parents[1]
read=lambda path:json.loads(path.read_text(encoding='utf8'))
manifest=read(data/'manifest.json')
split=read(here/'OPENING_ABC_1226.json')['split']
reports=[]
for src in manifest['rows']:
    seed=src['seed']
    d=root/'route3'/src['source_batch']/str(seed)
    r=read(d/'result.json')
    assert r['seed']==seed
    phases={}
    edges=[]
    previous=None
    with (d/'trace.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            t,p=row['tick'],row['phase']
            assert t not in phases and (previous is None or previous<t)
            if previous is not None and p!=phases[previous]:
                edges.append([previous,t,phases[previous],p])
            phases[t]=p
            previous=t
    intervals=[]
    for tr in r['transitions']:
        start,end=tr['start'],tr['end']
        support=Counter(v for k,v in phases.items() if start<=k<end)
        intervals.append(dict(phase=tr['phase'],start=start,end=end,support=support,
                              observed_at_start=phases.get(start),previous=phases.get(start-1)))
    reports.append(dict(seed=seed,split='train' if seed in split['train'] else 'val',
                        ticks=r['ticks'],observed=len(phases),phases=Counter(phases.values()),
                        phase_changes=edges,intervals=intervals,source=str(d.relative_to(root))))
totals={}
for group in ('train','val'):
    rr=[r for r in reports if r['split']==group]
    transitions=[tr for r in rr for tr in r['intervals'] if tr['start']>0]
    totals[group]=dict(maps=len(rr),ticks=sum(r['ticks'] for r in rr),
        recorded=sum(r['observed'] for r in rr),
        phase_counts=sum((r['phases'] for r in rr),Counter()),
        map_counts=Counter(k for r in rr for k in r['phases']),
        changes=sum(len(r['phase_changes']) for r in rr),
        adjacent_changes=sum(b==a+1 for r in rr for a,b,_,_ in r['phase_changes']),
        interval_starts=len(transitions),
        matched_starts=sum(t['observed_at_start']==t['phase'] for t in transitions),
        missing_starts=sum(t['observed_at_start'] is None for t in transitions),
        matched_with_previous=sum(t['observed_at_start']==t['phase'] and t['previous'] is not None for t in transitions))
out=dict(scope='Sparse trace only. Adjacent changes use consecutive ticks. Transition intervals exclude start=0 in summary. Missing entries are not labels.',totals=totals,maps=reports)
(here/'GPT_MANAGER_COVERAGE.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(totals))
