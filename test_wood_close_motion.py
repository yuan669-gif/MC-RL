"""Natural-map stopping validation and gated first-log smoke test."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from train_spatial_wood import ROOT, write_json
from verify_wood_approach import read
from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal, lateral_depth
from wood_trunk_range import camera_basis


sys.path.insert(0, '/home/nxz/mc_upstream')
sys.path.insert(0, str(ROOT / 'experiments/wood_feedback_20261210/code'))
from final_bc_wood.features import snapshot
from minerl.herobraine.hero import handlers
from survive_day.survive_specs import SurviveDayEnvSpec, require_java8
from survive_day.wrappers import SurviveDayWrapper


DATA = ROOT / 'diagnostics/wood_approach_20261211'
OUT = ROOT / 'diagnostics/wood_close_20261211'
TEST_MAPS = (33402, 33425, 33562, 33563)
OBSERVATIONS = {'pov', 'inventory', 'equipped_items', 'life_stats', 'location_stats'}
PREFERRED_STANDOFF = 2.5
VERIFICATION_RANGE = 4.0
BLOCKED_SWING_RANGE = 3.0


class PositionedSurvival(SurviveDayEnvSpec):
    def __init__(self, seed, placement):
        self.placement = placement
        super().__init__(world_seed=seed, resolution=(64, 64))

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(**self.placement)]


def position(state):
    return np.array([state[key] for key in ('x', 'y', 'z')])


def ray_block_distance(state, block):
    """Score the final pose against a previously audited block, after deciding."""
    origin = position(state) + np.array([0, 1.62, 0])
    direction = camera_basis(state)[:, 2]
    low, high = 0., math.inf
    for coord, component, base in zip(origin, direction, block):
        if abs(component) < 1e-8:
            if not base <= coord <= base + 1:
                return None
            continue
        x, y = sorted(((base - coord) / component, (base + 1 - coord) / component))
        low, high = max(low, x), min(high, y)
        if high < low:
            return None
    return float(low)


def test_case(env, model, focal, collect_first_log=False):
    obs = env.reset()
    if not set(obs).issubset(OBSERVATIONS):
        raise RuntimeError(f'Unexpected observation keys: {set(obs) - OBSERVATIONS}')
    state = snapshot(obs)
    trace, frames = [], []
    stop = None
    fit = None
    probes = []
    initial_confirmation = None
    final_confirmation = None
    estimated_remaining = None
    approach_blocked = False
    pickup = None

    def step(phase, **overrides):
        nonlocal obs, state
        action = env.action_space.no_op()
        action.update(overrides)
        obs, _, done, _ = env.step(action)
        state = snapshot(obs)
        frames.append(obs['pov'].copy())
        trace.append(dict(phase=phase, state={key: float(state[key]) for key in
                                             ('x', 'y', 'z', 'yaw', 'pitch', 'air', 'life', 'log')}, action=overrides))
        if done or state['air'] < 290 or state['life'] < 18:
            raise ValueError('unsafe_path')

    def settle(phase, ticks=9):
        for _ in range(ticks):
            step(phase)

    def walk(phase, action_key, direction, desired, max_ticks):
        origin = position(state)
        progress = []
        for _ in range(max_ticks):
            step(phase, **{action_key: 1, 'sneak': 1})
            if abs(state['y'] - origin[1]) > .55:
                raise ValueError('uneven_path')
            distance = float((position(state) - origin) @ direction)
            progress.append(distance)
            if distance >= desired:
                break
            if len(progress) > 8 and progress[-1] - progress[-9] < .04:
                break
        settle(phase + '_settle')
        return float((position(state) - origin) @ direction)

    try:
        settle('start', 12)
        first = state.copy()
        initial_confirmation = model.confirm(obs['pov'])
        if not initial_confirmation['confirmed']:
            raise ValueError('initial_trunk_not_confirmed')
        right, _, forward = camera_basis(first).T
        heading = forward.copy()
        heading[1] = 0.
        heading /= np.linalg.norm(heading)
        for action, reverse, vector in [('right', 'left', right), ('left', 'right', -right)]:
            probe_start = state.copy()
            reference = obs['pov'].copy()
            lateral = walk(f'probe_{action}', action, vector, .64, 27)
            if lateral >= .45:
                fit = lateral_depth(reference, obs['pov'], probe_start, state, focal)
            probes.append(dict(direction=action, measured_travel=lateral, fit=fit))
            if lateral > .08:
                walk(f'return_from_{action}', reverse, -vector, lateral - .06, 27)
            if abs((position(state) - position(first)) @ right) > .18:
                raise ValueError('failed_to_return_to_heading')
            if fit is not None:
                break
        if fit is None:
            raise ValueError('no_reliable_parallax')
        target = position(probe_start) + forward * fit['distance']
        along = float((target - position(state)) @ heading)
        vertical = target[1] - state['y']
        advance = along - math.sqrt(max(0., PREFERRED_STANDOFF**2 - vertical**2))
        if along < 0 or advance > 3.5:
            raise ValueError('unreasonable_forward_move')
        if advance > .08:
            moved = walk('move_toward_trunk', 'forward', heading, advance - .06, 88)
            approach_blocked = moved < advance - .25
        estimated_remaining = float(np.linalg.norm(target - position(state)))
        final_confirmation = model.confirm(obs['pov'])
        if not final_confirmation['confirmed']:
            raise ValueError('final_trunk_not_confirmed')
        if estimated_remaining > (BLOCKED_SWING_RANGE if approach_blocked else VERIFICATION_RANGE):
            raise ValueError('forward_obstructed_outside_allowance' if approach_blocked else 'outside_reach_allowance')
        stop = state.copy()
        reason = 'would_swing_after_partial_approach' if approach_blocked else 'would_swing'
    except ValueError as exc:
        reason = str(exc)

    if collect_first_log and stop is not None:
        limit = min(3.4, estimated_remaining + .9)
        pickup = dict(attack_ticks=0, pickup_ticks=0, forward_travel=0., first_log_tick=None, reason='no_log_gain')
        start_logs = state['log']
        try:
            for _ in range(72):
                step('first_swing', attack=1)
                pickup['attack_ticks'] += 1
                if state['log'] > start_logs:
                    break
            progress = []
            for _ in range(75):
                if state['log'] > start_logs or pickup['forward_travel'] >= limit:
                    break
                step('pick_up_log', forward=1, sneak=1)
                pickup['pickup_ticks'] += 1
                pickup['forward_travel'] = float((position(state) - position(stop)) @ heading)
                progress.append(pickup['forward_travel'])
                if len(progress) > 8 and progress[-1] - progress[-9] < .04:
                    pickup['reason'] = 'pickup_obstructed'
                    break
            if state['log'] > start_logs:
                pickup.update(reason='log_in_inventory', first_log_tick=len(trace))
        except ValueError as exc:
            pickup['reason'] = str(exc)
        pickup['logs_gained'] = int(state['log'] - start_logs)

    return dict(reason=reason, stop=stop, fit=fit, trace=trace, frames=frames,
                pickup=pickup,
                probes=probes, initial_confirmation=initial_confirmation, final_confirmation=final_confirmation,
                estimated_remaining=estimated_remaining, approach_blocked=approach_blocked,
                final_pose={key: state[key] for key in ('x', 'y', 'z', 'yaw', 'pitch')},
                observation_keys=sorted(obs))


def main(seeds, out, validate_from=None):
    torch.set_num_threads(1)
    require_java8()
    focal = read(ROOT / 'diagnostics/wood_trunk_range_20261211/calibration.json')['focal']
    checkpoint = ROOT / CHECKPOINT_SOURCE
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if validate_from is not None:
        summary = read(validate_from / 'complete.json')
        manifest = read(validate_from / 'manifest.json')
        verified = read(validate_from / 'results.json')
        assert summary['deployment_eligible'] and not summary['attack_executed']
        assert set(seeds) == {row['seed'] for row in verified}
        assert all(row['within_verification_range'] for row in verified)
        assert manifest['checkpoint_sha256'] == checkpoint_hash and manifest['focal'] == focal
        assert manifest['verification_distance'] == VERIFICATION_RANGE
    out.mkdir(parents=True, exist_ok=False)
    model = FrozenTrunkSignal(checkpoint)
    write_json(out / 'manifest.json', dict(seeds=seeds, focal=focal, target_stop_distance=PREFERRED_STANDOFF,
        verification_distance=VERIFICATION_RANGE, blocked_swing_estimated_distance=BLOCKED_SWING_RANGE,
        startup='Poses from previously audited, centered natural-tree samples. No extra observations.',
        checkpoint=CHECKPOINT_SOURCE, checkpoint_sha256=checkpoint_hash, training=False,
        validated_from=str(validate_from) if validate_from is not None else None))
    results = []
    for seed in seeds:
        folder = DATA / str(seed)
        archive = read(folder / 'result.json')
        trial = next(t for t in archive['trials'] if t['requested_range'] == 4.67)
        raw = json.loads((folder / 'records.jsonl').read_text().splitlines()[trial['stationary']])
        placement = {key: raw['state'][key] for key in ('x', 'y', 'z', 'yaw', 'pitch')}
        assert raw['same_target'] and raw['hit_block'] == archive['target_block']
        spec = PositionedSurvival(seed, placement)
        env = SurviveDayWrapper(spec.make(), action_repeat=1, strip_reward=True,
                                max_episode_steps=460 if validate_from is not None else 300)
        try:
            case = test_case(env, model, focal, collect_first_log=validate_from is not None)
        finally:
            env.close()
        target = archive['target_block']
        stop = case.pop('stop')
        distance = ray_block_distance(stop, target) if stop is not None else None
        final_distance = ray_block_distance(case['final_pose'], target)
        result = dict(seed=seed, initial_recorded_distance=raw['full_ray']['distance'],
                      final_target_distance=final_distance, swing_target_distance=distance,
                      within_preferred_standoff=distance is not None and 2 <= distance <= 3,
                      within_verification_range=distance is not None and distance <= VERIFICATION_RANGE,
                      would_swing=stop is not None, **{key: case[key] for key in
                                                       ('reason', 'fit', 'probes', 'initial_confirmation',
                                                        'final_confirmation', 'estimated_remaining', 'approach_blocked',
                                                        'observation_keys', 'final_pose', 'pickup')})
        dest = out / str(seed)
        dest.mkdir()
        np.savez_compressed(dest / 'frames.npz', pov=np.stack(case['frames']))
        write_json(dest / 'trace.json', case['trace'])
        write_json(dest / 'result.json', result)
        results.append(result)
        write_json(out / 'results.json', results)
        print('WOOD_CLOSE_MOTION', json.dumps(result), flush=True)
    qualified = set(seeds) == set(TEST_MAPS) and all(row['within_verification_range'] for row in results)
    attacked = any(row['pickup'] and row['pickup']['attack_ticks'] for row in results)
    collected = sum(bool(row['pickup'] and row['pickup']['logs_gained'] > 0) for row in results)
    write_json(out / 'complete.json', dict(cases=len(results), deployment_eligible=qualified and validate_from is None,
                 attack_executed=attacked, cases_with_log=collected if validate_from is not None else None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=TEST_MAPS)
    parser.add_argument('--validate-from', type=Path, help='Successful stopping validation required for first-log testing.')
    args = parser.parse_args()
    main(args.seeds, args.out, args.validate_from)
