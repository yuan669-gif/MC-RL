"""Serial, paired game evaluation for the plain and short wood BC checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from compare_wood_scene_bc import CODE, EXPERIMENT, ROOT, read, score, totals, write


CHECKPOINTS = {
    'plain_bc': EXPERIMENT / 'plain_bc/best.pt',
    'level_bc': ROOT / 'experiments/wood_level_bc_20261211/best.pt',
}
SINGLE = ROOT / 'experiments/wood_single_bc_20261211'
OLD_GAME = EXPERIMENT / 'game_validation'
DESTINATION = ROOT / 'experiments/wood_level_bc_20261211/game_validation'
POSE_KEYS = ('x', 'y', 'z', 'yaw', 'pitch')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spawn(seed):
    start = read(OLD_GAME / 'plain_bc' / str(seed) / 'initial.json')['state']
    return {key: start[key] for key in POSE_KEYS}


def run_worker(case, arm, seed, ticks, mode, single_pickup=False):
    import torch
    from benchmark_wood import run_episode
    from test_wood_close_motion import PositionedSurvival
    from survive_day.survive_specs import require_java8
    from survive_day.wrappers import SurviveDayWrapper

    torch.set_num_threads(1)
    require_java8()
    env = SurviveDayWrapper(PositionedSurvival(seed, spawn(seed)).make(), action_repeat=1, strip_reward=True)
    checkpoint = SINGLE / 'best.pt' if arm == 'single_bc' else CHECKPOINTS[arm]
    run_episode(seed, mode, ticks, case, checkpoint=checkpoint, batch_three=not single_pickup,
                env=env, single_pickup=single_pickup)


def case_result(arm, seed, ticks, mode, single_pickup=False):
    destination = SINGLE / 'game_validation' if single_pickup else DESTINATION
    folder = destination / arm
    case = folder / str(seed)
    if not (case / 'result.json').exists():
        for attempt in range(1, 3):
            if case.exists():
                previous = next(folder / f'{seed}_incomplete_{i}' for i in range(1, 100)
                                if not (folder / f'{seed}_incomplete_{i}').exists())
                case.rename(previous)
            free = shutil.disk_usage('/mnt/c').free / 2**30
            print(f'WOOD_LEVEL_EVAL_START {arm} {seed} attempt={attempt} C_free_GiB={free:.2f}', flush=True)
            if free < 4:
                raise RuntimeError(f'C: has only {free:.2f} GiB free; stopped before launching MineRL')
            log = folder / f'{seed}.log'
            command = [
                'xvfb-run', '-a', sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker', arm, '--seed', str(seed), '--ticks', str(ticks), '--mode', mode,
                '--code-dir', str(CODE), '--case', str(case),
            ]
            if single_pickup:
                command.append('--single-pickup')
            with log.open('a', encoding='utf-8') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if process.returncode == 0:
                break
        else:
            raise RuntimeError(f'{arm} on map {seed} failed twice; see {log}')

    result = read(case / 'result.json')
    assert result['seed'] == seed and result['budget_ticks'] == ticks and result['mode'] == mode
    assert result['big_yaw'] == 30
    if single_pickup:
        assert result['harvest'] == 'one_log_at_a_time'
    else:
        assert result['cut_order'] == ['initial', 'below', 'above']
    start = result['initial']['state']
    assert all(abs(start[key] - value) < .05 for key, value in spawn(seed).items()), (seed, start)
    report = score(case, group_micro_moves=True)
    report['start_pose'] = {key: start[key] for key in POSE_KEYS}
    if single_pickup:
        report['third_log_tick'] = result['third_log_tick']
    write(case / 'recovery.json', report)
    return report


def main(single_pickup=False):
    destination = SINGLE / 'game_validation' if single_pickup else DESTINATION
    candidate = 'single_bc' if single_pickup else 'level_bc'
    weights = {'plain_bc': CHECKPOINTS['plain_bc'], candidate: (SINGLE / 'best.pt' if single_pickup else CHECKPOINTS['level_bc'])}
    plan = read(EXPERIMENT / 'dataset.json')
    previous = read(OLD_GAME / 'manifest.json')
    training = read(weights[candidate].parent / 'training.json')
    completion = read(weights[candidate].parent / 'complete.json')
    assert completion['training_complete']
    seeds, ticks, mode = previous['seeds'], previous['tick_budget'], previous['mode']
    assert plan['game_protocol']['seeds'] == seeds and previous['action_repeat'] == 1
    assert not set(seeds) & (set(training['train_maps']) | set(training['development_maps']))
    checkpoints = {name: digest(path) for name, path in weights.items()}
    baseline = checkpoints['plain_bc']
    parent = digest(CHECKPOINTS['level_bc']) if single_pickup else baseline
    assert baseline == previous['checkpoints']['plain_bc'] and parent == training['checkpoint_sha256']
    files = ('benchmark_wood.py', 'wood_batch_controller.py', 'wood_close_signal.py', 'compare_wood_scene_bc.py')
    control = 'same 30-degree turn and three-log controller for both checkpoints'
    if single_pickup:
        files += ('wood_single_controller.py',)
        control = 'same 30-degree turn and close single-log pickup controller for both checkpoints'
    manifest = dict(seeds=seeds, tick_budget=ticks, mode=mode, action_repeat=1, observations='standard',
                    checkpoints=checkpoints, poses={str(seed): spawn(seed) for seed in seeds},
                    control=control,
                    code={name: digest(ROOT / name) for name in files}, training=False)
    destination.mkdir(exist_ok=True)
    manifest_file = destination / 'manifest.json'
    if manifest_file.exists():
        assert read(manifest_file) == manifest
    else:
        write(manifest_file, manifest)
    for arm in weights:
        (destination / arm).mkdir(exist_ok=True)

    results = {arm: {} for arm in weights}
    arms = tuple(weights)
    for i, seed in enumerate(seeds):
        for arm in (arms if i % 2 == 0 else arms[::-1]):
            report = case_result(arm, seed, ticks, mode, single_pickup)
            results[arm][seed] = report
            write(destination / 'progress.json', results)
            print('WOOD_LEVEL_EVAL_CASE', arm, seed, report['first_log_tick'],
                  f'{report["recovered"]}/{report["recovery_attempts"]}', flush=True)

    by_arm = {arm: totals(cases.values()) for arm, cases in results.items()}
    if single_pickup:
        for arm, aggregate in by_arm.items():
            aggregate['maps_with_three_logs'] = sum(row['third_log_tick'] is not None for row in results[arm].values())
    plain, level = by_arm['plain_bc'], by_arm[candidate]
    gate = dict(first_log_improved=level['first_log_rate'] > plain['first_log_rate'],
                recovery_improved=(plain['recovery_rate'] is not None and level['recovery_rate'] is not None
                                   and level['recovery_rate'] > plain['recovery_rate']))
    pairs = {seed: {arm: results[arm][seed] for arm in arms} for seed in seeds}
    report = dict(game_validation_complete=True, totals=by_arm, pairs=pairs, gate=gate,
                  eligible_for_dapg=all(gate.values()))
    write(destination / 'comparison.json', report)
    print('WOOD_LEVEL_EVAL_COMPLETE', json.dumps({k: report[k] for k in ('totals', 'gate', 'eligible_for_dapg')}),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=(*CHECKPOINTS, 'single_bc'))
    parser.add_argument('--single-pickup', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--ticks', type=int)
    parser.add_argument('--mode', choices=('argmax', 'sample'))
    parser.add_argument('--case', type=Path)
    parser.add_argument('--code-dir', type=Path)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.case, args.worker, args.seed, args.ticks, args.mode, args.single_pickup)
    else:
        main(args.single_pickup)
