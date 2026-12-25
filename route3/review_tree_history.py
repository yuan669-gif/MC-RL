"""Offline tree decision replay. Recorded observations only, never read future frames."""
import json
from pathlib import Path
from statistics import median
from explore_first import TreeHistory, TREE_CHECK

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def analyze(p):
    result=read(p)
    hist=TreeHistory()
    first=result['times'].get('log1')
    third=result['times'].get('log3')
    old_entry=result['night']['start']
    with (p.parent/'trace.jsonl').open(encoding='utf8') as f:
        for line in f:
            d=json.loads(line)
            if d['tick']>=TREE_CHECK:
                break
            if d['phase'] in ('wood','explore'):
                hist.observe(d['tick'],d['state'],d['macro'],d['detail'])
    if first is not None and first<=TREE_CHECK:
        hist.inventory(first,dict(log=1))
    # Replay of persistent evidence only. A legacy episode that entered
    # shelter early lacks all subsequent views of the outside world.
    return dict(path=p.parent.relative_to(HERE).as_posix(),seed=result['seed'],
                first_log=first,third=third,seen=hist.first,earlier_shelter=(
                old_entry if old_entry is not None and old_entry<TREE_CHECK else None))


def main():
    history=[]
    for p in sorted((HERE/'coal').glob('**/23/result.json')):
        d=read(p)
        handoff=d.get('refuge',{}).get('handoff')
        sealed=d.get('night',{}).get('confirmed')
        if handoff and handoff<TREE_CHECK and sealed:
            history.append(dict(path=p.parent.relative_to(HERE).as_posix(),
                search=d['refuge']['search_start'],handoff=handoff,confirmed=sealed,
                after_selection=sealed-handoff,total=sealed-d['refuge']['search_start']))
    checks={}
    for key in ('after_selection','total'):
        times=[r[key] for r in history]
        checks[key]=dict(n=len(times),median=median(times),minimum=min(times),maximum=max(times),
                         at_2200=sum(x<=200 for x in times),at_2300=sum(x<=100 for x in times))
    paths=sorted((HERE/'coal/arms01').glob('*/*/result.json'))
    rows=[analyze(p) for p in paths]
    other=[analyze(p) for p in sorted((HERE/'sprint03').glob('*/result.json'))]
    def counts(batch):
        late=[r for r in batch if r['first_log'] and r['first_log']>TREE_CHECK]
        return dict(n=len(batch),late_first=len(late),protected=sum(bool(r['seen']) for r in late),
                    late_then_three=sum(bool(r['third']) for r in late),
                    early_candidates=[r['path'] for r in batch if not r['seen']])
    out=dict(budget=checks,budget_sources=history,arms=counts(rows),arms_rows=rows,
             sprint03=counts(other),sprint03_rows=other)
    print(checks,out['arms'],out['sprint03'])
    (HERE/'tree_history_replay.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
