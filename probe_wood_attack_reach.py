"""Measure actual block breaking at fixed ray distances in a test world."""

import hashlib
import json
from pathlib import Path

import numpy as np

from check_crosshair_alignment import (AlignmentSpec, CAPTURE, SurviveDayWrapper, handlers,
                                       require_java8, snapshot)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/wood_boundary_errors_20261211/attack_probe'


class AttackProbeSpec(AlignmentSpec):
    distance = 3.9

    def create_agent_start(self):
        return [handlers.AgentStartPlacement(x=.5, y=64, z=5-self.distance, yaw=0, pitch=0)]

    def create_server_decorators(self):
        blocks = ('<DrawCuboid x1="-3" y1="63" z1="-3" x2="4" y2="63" z2="9" type="stone"/>'
                  '<DrawBlock x="0" y="65" z="5" type="log"/>'
                  '<DrawBlock x="0" y="65" z="7" type="stone"/>')
        return [handlers.DrawingDecorator(blocks)]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    require_java8()
    spec = AttackProbeSpec(world_seed=33550, resolution=(64, 64))
    env = SurviveDayWrapper(spec.make(), action_repeat=1, strip_reward=True, max_episode_steps=200)
    results = []
    try:
        for wanted in (3.9, 4.25, 4.7):
            spec.distance = wanted
            obs = env.reset()
            no_op = env.action_space.no_op()
            for _ in range(12):
                obs, _, _, _ = env.step(no_op)
            state = snapshot(obs)
            initial = CAPTURE['raw']['LineOfSight']
            assert initial['type'] == 'log' and abs(initial['distance'] - wanted) < .06, (wanted, initial)
            frames = [obs['pov'].copy()]
            trace = []
            broke_at = None
            for tick in range(1, 101):
                obs, _, done, _ = env.step(dict(no_op, attack=1))
                now = snapshot(obs)
                ray = CAPTURE['raw'].get('LineOfSight')
                assert max(abs(state[key] - now[key]) for key in ('x', 'y', 'z', 'yaw', 'pitch')) < .01
                frame = obs['pov'].copy()
                frames.append(frame)
                trace.append(dict(tick=tick, ray=ray, log=now['log'], frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest()))
                if ray and ray['type'] == 'stone' and abs(ray['z'] - 7) < .01:
                    broke_at = tick
                    break
                if done:
                    raise RuntimeError('Probe world exited before the attack budget.')
            result = dict(requested_distance=wanted, measured_distance=initial['distance'],
                          engine_in_range=initial['inRange'], block_broken=broke_at is not None,
                          break_tick=broke_at, attack_ticks=len(trace))
            tag = str(wanted).replace('.', '_')
            np.savez_compressed(OUT / f'{tag}_frames.npz', pov=np.stack(frames))
            (OUT / f'{tag}_trace.json').write_text(json.dumps(trace, indent=2))
            results.append(result)
            (OUT / 'results.json').write_text(json.dumps(results, indent=2))
            print('ATTACK_REACH_CASE', json.dumps(result), flush=True)
    finally:
        env.close()
    (OUT / 'complete.json').write_text(json.dumps(dict(cases=len(results), training=False)))


if __name__ == '__main__':
    main()
