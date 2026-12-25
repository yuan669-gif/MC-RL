"""Verify three-log pickup from a known, initially centered trunk."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from wood_batch_controller import BIG_YAW, WoodBatch, macro_turn_steps
from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, '/home/nxz/mc_upstream')
sys.path.insert(0, str(ROOT / 'experiments/wood_feedback_20261210/code'))
from final_bc_wood.features import snapshot
from final_bc_wood.macros import expand
from minerl.herobraine.hero import handlers
from survive_day.survive_specs import SurviveDayEnvSpec, require_java8
from survive_day.wrappers import SurviveDayWrapper


class StackSpec(SurviveDayEnvSpec):
    def create_agent_start(self):
        return [handlers.AgentStartPlacement(x=.5, y=64, z=2.4, yaw=0, pitch=0)]

    def create_server_world_generators(self):
        return [handlers.FlatWorldGenerator(force_reset=True, generatorString='3;7,2*3,2;1;')]

    def create_server_decorators(self):
        blocks = ('<DrawCuboid x1="-8" y1="63" z1="-8" x2="8" y2="63" z2="12" type="stone"/>'
                  '<DrawCuboid x1="0" y1="64" z1="5" x2="0" y2="66" z2="5" type="log"/>')
        return [handlers.DrawingDecorator(blocks)]

    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=False, start_time=6000),
                handlers.WeatherInitialCondition('clear'), handlers.SpawningInitialCondition(allow_spawning=False)]


def main(out, seed, recorded_start=None):
    torch.set_num_threads(1)
    require_java8()
    out.mkdir(parents=True, exist_ok=False)
    if recorded_start is None:
        spec = StackSpec(world_seed=seed, resolution=(64, 64))
    else:
        from test_wood_close_motion import PositionedSurvival
        state = json.loads(recorded_start.read_text())['state']
        placement = {key: state[key] for key in ('x', 'y', 'z', 'yaw', 'pitch')}
        spec = PositionedSurvival(seed, placement)
    env = SurviveDayWrapper(spec.make(), action_repeat=1, strip_reward=True, max_episode_steps=1000)
    detector = FrozenTrunkSignal(ROOT / CHECKPOINT_SOURCE)
    batch = WoodBatch(lambda rgb: detector.confirm(rgb)['confirmed'])
    trace, frames = [], []
    try:
        obs = env.reset()
        assert set(obs).issubset({'pov', 'inventory', 'equipped_items', 'life_stats', 'location_stats'})
        state = snapshot(obs)

        def emit(macro):
            nonlocal obs, state
            start = dict(state)
            done = False
            commands = batch.motion_steps(expand(macro, state, 8), macro)
            for override in macro_turn_steps(commands, macro):
                for _ in range(1 if macro == 'tree_step' else 8):
                    obs, _, done, _ = env.step(dict(env.action_space.no_op(), **override))
                    if done:
                        break
                if done:
                    break
            state = snapshot(obs)
            frames.append(obs['pov'].copy())
            trace.append(dict(macro=macro, phase=batch.phase, breaks=getattr(batch, 'confirmed', 0),
                              before={k:start[k] for k in ('x', 'y', 'z', 'yaw', 'pitch', 'log')},
                              after={k:state[k] for k in ('x', 'y', 'z', 'yaw', 'pitch', 'log')}))
            return done

        emit('noop')
        emit('turn_left_big')
        emit('turn_right_big')
        for direction, row in zip((-1, 1), trace[1:3]):
            observed = (row['after']['yaw'] - row['before']['yaw'] + 180) % 360 - 180
            assert abs(observed - direction * BIG_YAW) < .05, row
        emit('noop')
        if recorded_start is None:
            assert abs(state['y'] - 64) < .05, state
        else:
            assert all(abs(state[key] - value) < .05 for key, value in placement.items()), state
        current = detector.confirm(obs['pov'])
        action = batch.start(obs['pov'], state)
        if action is not None:
            done = emit(action)
            for _ in range(58):
                if done or not batch.active:
                    break
                done = emit(batch.choose(obs['pov'], state))
        batch.finish_episode(state)
        assert all(row['breaks'] == 3 for row in trace if row['macro'] in ('forward', 'tree_step'))
        np.savez_compressed(out / 'frames.npz', pov=np.stack(frames))
        (out / 'trace.json').write_text(json.dumps(trace, indent=2))
        result = dict(seed=seed, recorded_start=str(recorded_start) if recorded_start else None,
                      yaw_verified=BIG_YAW, first_log_confirmation=current, batches=batch.attempts,
                      final_logs=state['log'], training=False)
        (out / 'result.json').write_text(json.dumps(result, indent=2))
        print('BATCH_FIXTURE_RESULT', json.dumps(result), flush=True)
        assert batch.attempts and batch.attempts[-1]['reason'] == 'batch_collected', result
        cuts = batch.attempts[-1]['breaks']
        assert [cut['target'] for cut in cuts] == ['initial', 'below', 'above'], cuts
        assert cuts[1]['pitch'] > cuts[0]['pitch'] > cuts[2]['pitch'], cuts
        assert all(row['after']['log'] == 0 for row in trace if row['breaks'] < 3)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=33555)
    parser.add_argument('--recorded-start', type=Path)
    args = parser.parse_args()
    main(args.out, args.seed, args.recorded_start)
