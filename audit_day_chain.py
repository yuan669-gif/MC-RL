"""Verify complete natural-spawn serial runs and export per-map evidence."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_case(path, budget):
    result = read(path/'result.json')
    initial = read(path/'initial.json')['state']
    previous = read(ROOT/'diagnostics/wood_eval_seeds_10'/path.name/'initial.json')['state']
    rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    assert rows[0]['tick'] == 0 and rows[0]['state'] == initial
    assert all(initial[k] == 0 for k in ('log', 'planks', 'stick', 'crafting_table',
                                          'wooden_sword', 'wooden_pickaxe'))
    assert all(a['end_tick'] == b['tick'] and a['end_state'] == b['state']
               for a, b in zip(rows, rows[1:]))
    assert rows[-1]['end_tick'] == result['ticks'] == result['survival_steps']
    assert rows[-1]['end_state'] == result['final_state']
    assert result['done'] or result['ticks'] == budget
    with np.load(path/'frames.npz') as data:
        assert data['ticks'].tolist() == [a['tick'] for a in rows] + [result['ticks']]
        assert data['frames'].shape == (len(rows)+1, 64, 64, 3)
    macros = Counter(a['macro'] for a in rows)
    holding = [a for a in rows if a['state']['hand'] == 'wooden_sword'
               and a['macro'] in ('dig_down', 'chop')]
    events = result['all_ticks']
    m = result['milestones']
    for item in ('log1', 'log3', 'placed', 'sword', 'pickaxe', 'wield'):
        if item in m['tools'] or item in m['craft']:
            assert events[item] == m['tools'].get(item, m['craft'].get(item))
    chain = ('log3', 'table', 'placed', 'sword', 'pickaxe', 'wield')
    complete = all(key in events for key in chain)
    if complete:
        assert events['log3'] < events['table'] < events['placed'] < events['sword'] < events['pickaxe']
        assert events['sword'] <= events['wield']
    end = result['final_state']
    survived = result['survived_day']
    if survived:
        assert result['ticks'] >= 23800 and end['life'] > 0
    return dict(seed=int(path.name), spawn_delta=round(sum((initial[k]-previous[k])**2
                for k in ('x', 'y', 'z'))**.5, 2), decisions=len(rows),
                **{k: events.get(k) for k in ('log1', *chain, 'sword_lost')},
                place_attempts=macros['place_table'], sword_attempts=macros['craft_sword'],
                pick_attempts=macros['craft_pickaxe'], sword_mining_starts=len(holding),
                **result['mining'], wood_in_time='log3' in m['wood'],
                craft_in_time='placed' in m['craft'], tools_in_time=result['tools_complete'],
                complete=complete, ticks=result['ticks'], alive_day=survived,
                both=complete and survived, life=end['life'], food=end['food'],
                final_sword=end['wooden_sword'], final_pick=end['wooden_pickaxe'])


def audit(path):
    m = read(path/'manifest.json')
    assert not (m['training'] or m['stop_at_tools'] or m['require_tools'])
    assert m['standard_observations'] and m['natural'] and m['action_repeat'] == 1
    assert m['seeds'] == read(path/'complete.json')
    for name, expected in m['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    log = (ROOT/'logs'/(path.name+'.log')).read_text(encoding='utf-8-sig')
    ordered = [line.split()[:2] for line in log.splitlines() if line.startswith(('START ', 'CLOSED '))]
    assert ordered == [[tag, str(seed)] for seed in m['seeds'] for tag in ('START', 'CLOSED')]
    results = [audit_case(path/str(seed), m['budget']) for seed in m['seeds']]
    with (path/'per_seed.csv').open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
