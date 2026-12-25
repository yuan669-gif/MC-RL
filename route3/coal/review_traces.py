"""Read-only trace analysis of finished, scored episodes. No game dependencies."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'arms01'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def pos(r):
    s = r['state']
    return s['x'], s['z']


def summarize(entry):
    arm, seed = entry['arm'], entry['seed']
    path = ROOT / arm / str(seed)
    result = read(path / 'result.json')
    assert result['version_sha'] == entry['version_sha']
    with (path / 'trace.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(line) for line in f]
    phases = {t['phase']: t for t in result['transitions']}
    exp = phases.get('explore', {})
    origin = entry['spawn'][0], entry['spawn'][2]
    distances = [math.dist(origin, pos(r)) for r in rows if r['tick'] <= 1600]
    h = [r for r in rows if r['phase'] == 'hunt']
    m = [r for r in rows if r['phase'] == 'mine']
    actions = Counter(r['macro'] for r in h)
    a = [r['tick'] for r in h if r['macro'] == 'attempt']
    hits = {r['detail']['attempt_tick']: r['detail']['feedback'] for r in h
            if r['detail'].get('feedback') in ('flash', 'no_flash')}
    cut = [t for t in a if t not in hits]
    target = [r for r in h if r['detail'].get('target')]
    attempts = ' '.join(str(t)+{'flash':'+','no_flash':'-'}.get(hits.get(t),'?') for t in a)
    times = entry['times']
    d = dict(seed=seed, arm=arm, explore_end=exp.get('end'), reason=exp.get('reason'),
             radius1600=round(max(distances), 2), dist32=int(entry['success']['explore']),
             log1=times['log1'], log3=times['log3'], hunt_rows=len(h), targets=len(target),
             confirmed=sum(bool(r['detail'].get('confirmed')) for r in target),
             approach=actions['approach'], lava=actions['lava_turn'], attempts=len(a),
             flash=sum(hits.get(t)=='flash' for t in a),
             no_flash=sum(hits.get(t)=='no_flash' for t in a), missing=len(cut), detail=attempts,
             meat=times['meat'], ate=times['ate'], hunt_radius=None, hunt_path=None,
             mine_start=times['mine'], mine_ticks=0, lateral=None, fits=None, last_still=None,
             max_blocked=None, peak_stone=None, flat=None, pick_last=None,
             stop=entry['stop'], survived=int(entry['completed_day']))
    if h:
        d['hunt_radius'] = round(max(math.dist(pos(h[0]), pos(r)) for r in h), 2)
        d['hunt_path'] = round(sum(math.dist(pos(r),pos(s)) for r,s in zip(h,h[1:])), 2)
    if m:
        phase = phases['mine']
        d['mine_ticks'] = phase['end']-phase['start']
        first = next((r for r in m if r['macro']=='chop'), None)
        if first:
            axis = 'x' if round(first['detail']['heading']/90) % 2 == 0 else 'z'
            offset = first['state'][axis] % 1
            d.update(lateral=round(offset,6), fits=int(.30 <= offset <= .70))
        for r in reversed(m):
            if math.dist(pos(m[-1]), pos(r)) > .2:
                break
            d['last_still'] = m[-1]['tick'] - r['tick']
        d.update(max_blocked=max(r['detail'].get('blocked',0) for r in m),
                 peak_stone=result['mining']['peak_stone'],
                 flat=int(any(r['detail'].get('flat') for r in m)),
                 pick_last=int(m[-1]['state']['wooden_pickaxe']))
    return d


def main():
    rows = [summarize(r) for r in read(ROOT / 'summary.json')['rows']]
    with (ROOT / 'trace_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['seed'], r['arm'], *[r[k] for k in [
            'hunt_rows','targets','confirmed','approach','lava','hunt_radius','hunt_path',
            'meat','ate','lateral','flat','last_still','detail']])
    for v in [[r for r in rows if r['seed'] in (11,23,47,83,149,211)], rows]:
        h = [r for r in v if r['hunt_rows']]
        m = [r for r in v if r['mine_ticks']]
        print(len(v), 'explore', Counter(r['reason'] for r in v), 'hunt',len(h),
              'positive', {k:sum(bool(r[k]) for r in h) for k in ['targets','confirmed','attempts','flash']},
              'counts', {k:sum(r[k] for r in h) for k in ['attempts','flash','no_flash','missing']})
        print('mine',len(m), 'in range/flat',Counter((r['fits'],r['flat']) for r in m),
              'still/non-flat',sum(r['last_still'] for r in m if not r['flat']),
              'total',sum(r['mine_ticks'] for r in m))


if __name__ == '__main__':
    main()
