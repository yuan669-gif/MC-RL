"""Summarize completed wood runs, keeping diagnostic and natural spawns separate."""
import argparse
from pathlib import Path

from compare_wood_navigation import metrics, read
from compare_wood_scene_bc import score, write
from replay_wood_navigation import replay


def summarize(folder):
    manifest = read(folder / 'manifest.json')
    seeds = manifest['seeds']
    if read(folder / 'complete.json') != seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Incomplete or repeated seed list')
    cases = []
    for seed in seeds:
        case = folder / str(seed)
        result = read(case / 'result.json')
        if (result['budget_ticks'] != manifest['budget'] or result['seed'] != seed
                or result['mode'] != 'argmax' or not result['navigation']
                or result['big_yaw'] != 30 or result['harvest'] != 'one_log_at_a_time'):
            raise ValueError(f'Unexpected protocol for {seed}')
        recovery = score(case, group_micro_moves=True)
        nav = replay(case)
        row = metrics(case)
        row.update(seed=seed, recovered=recovery['recovered'], stalls=recovery['recovery_attempts'],
                   censored=recovery['censored'], detours=nav['events'],
                   automatic=sum(a['automatic_pickup'] for a in result['single_attempts']))
        cases.append(row)
    totals = {key: sum(c[key] for c in cases) for key in
              ('recovered', 'stalls', 'censored', 'confirmed_exits', 'automatic', 'logs')}
    totals.update(maps=len(seeds), first=sum(c['first'] is not None for c in cases),
                  third=sum(c['third'] is not None for c in cases))
    return dict(spawn=manifest['starting_poses_from'], totals=totals, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    report = summarize(folder)
    write(folder / 'summary.json', report)
    print(report['totals'])
    for row in report['cases']:
        print(row['seed'], row['first'], row['third'], row['recovered'], row['stalls'],
              row['confirmed_exits'], row['offline_nav_net'])
