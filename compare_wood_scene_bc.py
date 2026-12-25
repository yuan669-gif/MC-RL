"""Run the preassigned standard-observation wood BC comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / 'experiments/wood_scene_bc_20261211'
OUT = EXPERIMENT / 'game_validation'
CODE = ROOT / 'experiments/wood_feedback_20261210/code'
ARMS = ('plain_bc', 'scene_weighted_bc')
LOCOMOTION = {'forward', 'forward_jump', 'back', 'swim_left', 'swim_right', 'tree_step'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temp.replace(path)


def xy(state):
    return state['x'], state['z']


def safe(row):
    return all(row[name]['life'] > 0 and row[name]['air'] >= 290 for name in ('state', 'end_state'))


def distance_moved(row, origin):
    return math.dist(origin, xy(row['end_state']))


def stalled(row):
    full_movement = row['macro'] != 'tree_step' or row['end_tick'] - row['tick'] >= 8
    return row['macro'] in LOCOMOTION and full_movement and safe(row) and distance_moved(row, xy(row['state'])) < .15


def group_short_steps(trace):
    """Compare continuous one-tick locomotion to the ordinary eight-tick macros."""
    grouped = []
    for row in trace:
        if (row['macro'] == 'tree_step' and grouped and grouped[-1]['macro'] == 'tree_step'
                and grouped[-1]['end_tick'] == row['tick'] and row['end_tick'] - grouped[-1]['tick'] <= 8
                and safe(grouped[-1]) and safe(row)):
            grouped[-1]['end_tick'] = row['end_tick']
            grouped[-1]['end_state'] = row['end_state']
        else:
            grouped.append(dict(row))
    return grouped


def recovery_events(trace):
    events = []
    index = 1
    while index < len(trace):
        if not (stalled(trace[index - 1]) and stalled(trace[index])):
            index += 1
            continue
        origin = xy(trace[index]['end_state'])
        end = min(index + 6, len(trace))
        progress = 0.
        status = 'failed' if end - index == 6 else 'censored'
        stop = end
        for j in range(index + 1, end):
            row = trace[j]
            if not safe(row):
                status, stop = 'unsafe', j + 1
                break
            progress = max(progress, distance_moved(row, origin))
            if row['macro'] in LOCOMOTION and distance_moved(row, origin) >= .5:
                status, stop = 'recovered', j + 1
                break
        events.append(dict(stalled_at_tick=trace[index]['end_tick'], status=status,
                           evaluated_macros=stop - index - 1, farthest_displacement=progress))
        # A sustained stall is one event. A late exit permits a new event
        # afterward, but does not turn this event into a five-macro success.
        index = stop + 1
        if status == 'failed':
            while index - 1 < len(trace):
                row = trace[index - 1]
                if not safe(row) or distance_moved(row, origin) >= .5:
                    break
                index += 1
    return events


def score(path, group_micro_moves=False):
    result = read(path / 'result.json')
    trace = [json.loads(line) for line in (path / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(trace) == result['decisions'] and trace[-1]['end_tick'] == result['ticks']
    if group_micro_moves:
        trace = group_short_steps(trace)
    events = recovery_events(trace)
    attempts = [event for event in events if event['status'] != 'censored']
    return dict(seed=result['seed'], first_log_tick=result['first_log_tick'], logs=result['final_state']['log'],
                start_frame=result['initial']['pov_sha256'], start_position=xy(result['initial']['state']),
                recovery_attempts=len(attempts), recovered=sum(e['status'] == 'recovered' for e in attempts),
                censored=len(events) - len(attempts), recovery_events=events)


def run_case(arm, seed, ticks, mode):
    case = OUT / arm / str(seed)
    if not (case / 'result.json').is_file():
        # Keep a failed attempt and its log separate when retrying startup.
        if case.exists():
            case.rename(case.with_name(case.name + '_previous'))
        for attempt in range(2):
            log = OUT / arm / f'{seed}_attempt{attempt + 1}.log'
            with log.open('w', encoding='utf-8') as stream:
                process = subprocess.run([
                    'xvfb-run', '-a', sys.executable, '-u', str(Path(__file__).resolve()),
                    '--code-dir', str(CODE), '--worker', arm, '--seed', str(seed),
                    '--mode', mode, '--ticks', str(ticks),
                ], stdout=stream, stderr=subprocess.STDOUT, check=False)
            if process.returncode == 0:
                break
            if attempt == 0 and case.exists():
                case.rename(case.with_name(case.name + '_attempt1'))
        else:
            raise RuntimeError(f'{arm} on map {seed} failed twice; see {log}')
    report = score(case)
    assert report['seed'] == seed
    write(case / 'recovery.json', report)
    return arm, seed, report


def totals(cases):
    got_log = sum(row['first_log_tick'] is not None for row in cases)
    attempts = sum(row['recovery_attempts'] for row in cases)
    succeeded = sum(row['recovered'] for row in cases)
    return dict(maps=len(cases), maps_with_first_log=got_log, first_log_rate=got_log / len(cases),
                recovered=succeeded, recovery_attempts=attempts,
                recovery_rate=succeeded / attempts if attempts else None,
                censored=sum(row['censored'] for row in cases))


def main(workers):
    data = read(EXPERIMENT / 'dataset.json')
    training = read(EXPERIMENT / 'complete.json')
    assert training['training_complete'] and set(training['best_epochs']) == set(ARMS)
    plan = data['game_protocol']
    seeds, ticks, mode = plan['seeds'], plan['tick_budget'], plan['mode']
    assert plan['action_repeat'] == 1
    assert len(set(seeds)) == len(seeds) and all(not set(seeds) & set(v) for v in data['maps'].values())
    manifest = dict(seeds=seeds, tick_budget=ticks, action_repeat=1, mode=mode, obs=plan['observations'],
                    best_epochs=training['best_epochs'], training=False,
                    checkpoints={arm: hashlib.sha256((EXPERIMENT / arm / 'best.pt').read_bytes()).hexdigest()
                                 for arm in ARMS})
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / 'manifest.json'
    if manifest_path.exists():
        assert read(manifest_path) == manifest
    else:
        write(manifest_path, manifest)
    for arm in ARMS:
        (OUT / arm).mkdir(exist_ok=True)
    pending = [(arm, seed) for i, seed in enumerate(seeds) for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    results = {arm: {} for arm in ARMS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_case, arm, seed, ticks, mode) for arm, seed in pending]
        for job in as_completed(futures):
            arm, seed, result = job.result()
            results[arm][seed] = result
            write(OUT / 'progress.json', results)
            print('WOOD_SCENE_GAME_CASE', arm, seed, result['first_log_tick'],
                  f"{result['recovered']}/{result['recovery_attempts']}", flush=True)

    pairs = {seed: {arm: results[arm][seed] for arm in ARMS} for seed in seeds}
    same_spawn = {seed: pair[ARMS[0]]['start_position'] == pair[ARMS[1]]['start_position']
                  for seed, pair in pairs.items()}
    totals_by_arm = {arm: totals(list(results[arm].values())) for arm in ARMS}
    plain, weighted = (totals_by_arm[name] for name in ARMS)
    gate = dict(first_log_improved=weighted['first_log_rate'] > plain['first_log_rate'],
                recovery_improved=(plain['recovery_rate'] is not None and weighted['recovery_rate'] is not None and
                                   weighted['recovery_rate'] > plain['recovery_rate']))
    report = dict(game_validation_complete=True, totals=totals_by_arm, pairs=pairs, same_spawn=same_spawn, gate=gate,
                  eligible_for_dapg=all(gate.values()))
    write(OUT / 'comparison.json', report)
    print('WOOD_SCENE_GAME_COMPLETE', json.dumps({'totals': totals_by_arm, 'gate': gate,
                                                  'eligible_for_dapg': report['eligible_for_dapg']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--worker', choices=ARMS)
    parser.add_argument('--code-dir', type=Path, default=CODE)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--mode', choices=('argmax', 'sample'), default='argmax')
    parser.add_argument('--ticks', type=int, default=2400)
    args = parser.parse_args()
    if args.worker:
        import torch
        from benchmark_wood import run_episode

        torch.set_num_threads(1)
        run_episode(args.seed, args.mode, args.ticks, OUT / args.worker / str(args.seed),
                    checkpoint=EXPERIMENT / args.worker / 'best.pt')
    else:
        if args.workers < 1:
            parser.error('--workers must be positive')
        main(args.workers)
