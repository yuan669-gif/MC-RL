"""Score saved benchmark_wood decisions without starting Minecraft or training."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from compare_wood_scene_bc import read, write, xy
from wood_navigation_reward import WoodNavigationReward


def replay(case):
    result = read(case / 'result.json')
    reward = WoodNavigationReward()
    events = []
    clock = 0
    excluded = 0
    for line in (case / 'trace.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['tick'] != clock or row['end_tick'] <= clock:
            raise ValueError(f'Non-contiguous trace in {case} at tick {clock}')
        clock = row['end_tick']
        prev, state = row['state'], row['end_state']
        active = reward.anchor is not None
        # A fixed post-clear scan is not a policy decision about detours.
        harvesting = bool(row.get('batch_phase') or row.get('root_scan'))
        # WoodProbe bypasses the policy during water recovery and active harvest.
        water = bool(row.get('water_recovery') or (row['input_index'] is None and not harvesting))
        value = reward.step(prev, state, row['macro'], clock - row['tick'],
                            harvesting=harvesting, water_recovery=water)
        if (harvesting or water or min(prev['air'], state['air']) < 290
                or row['macro'] == 'chop' or state['log'] > prev['log']):
            excluded += 1
            if value:
                raise ValueError(f'Unexpected navigation reward in {case} at tick {clock}')
        if not active and reward.anchor is not None:
            events.append(dict(start=clock, anchor=reward.anchor, outcome='open', penalty=0., bonus=0.))
        if value < 0:
            events[-1]['penalty'] += value
        if active and reward.anchor is None:
            event = events[-1]
            event.update(end=clock, outcome='exit' if value > 0 else 'reset', bonus=value)
            if value > 0:
                event['exit_distance'] = round(math.dist(event['anchor'], xy(state)), 3)
                if value > -.75 * event['penalty'] + 1e-8 or event['exit_distance'] < 5:
                    raise ValueError(f'Unverified detour in {case} at tick {clock}')
    if clock != result['ticks']:
        raise ValueError(f'Incomplete trace in {case}')
    penalty = sum(event['penalty'] for event in events)
    bonus = sum(event['bonus'] for event in events)
    for event in events:
        event['penalty'] = round(event['penalty'], 7)
        event['bonus'] = round(event['bonus'], 7)
    return dict(seed=result['seed'], first_log_tick=result['first_log_tick'],
                third_log_tick=result['third_log_tick'], excluded_decisions=excluded,
                confirmed_exits=sum(event['outcome'] == 'exit' for event in events),
                penalty=round(penalty, 6), bonus=round(bonus, 6), net=round(penalty + bonus, 6),
                events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path, help='Completed benchmark directories')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    reports = {}
    for run in args.runs:
        cases = sorted(path.parent for path in run.rglob('trace.jsonl'))
        if not cases:
            parser.error(f'No traces in {run}')
        reports[str(run)] = [replay(case) for case in cases]
    source = Path(__file__).with_name('wood_navigation_reward.py')
    write(args.out, dict(offline=True, reward_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         runs=reports))


if __name__ == '__main__':
    main()
