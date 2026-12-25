"""Standard-observation short probe (no privileged data) for the wood detector."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from survive_day.constants import MAX_EPISODE_STEPS
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper

from .config import IMAGE_SIZE
from .detector import WoodDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=51014)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = WoodDetector(args.weights, device='cpu')
    # The stock make_env helper has a 64px default; probe constructs the same
    # standard spec with native 128px without changing survive_day.
    spec = SurviveDayEnvSpec(world_seed=str(args.seed), resolution=(IMAGE_SIZE, IMAGE_SIZE))
    env = SurviveDayWrapper(spec.make(), action_repeat=1, strip_reward=True,
                            max_episode_steps=MAX_EPISODE_STEPS)
    timings = []
    frames = []
    try:
        obs = env.reset()
        no_op = env.action_space.no_op()
        for i in range(args.frames):
            rgb = np.asarray(obs['pov'], dtype=np.uint8)
            t0 = time.perf_counter()
            det = detector.detect(rgb)
            timings.append((time.perf_counter() - t0) * 1000.0)
            frames.append(dict(frame=i, detections=det))
            for _ in range(8):
                a = dict(no_op)
                a['camera'] = np.array([0.0, 15.0 / 8.0], dtype=np.float32)
                obs, _, done, _ = env.step(a)
                if done:
                    break
            if done:
                break
    finally:
        env.close()
    payload = dict(seed=args.seed, frames=len(frames), p50_ms=float(np.percentile(timings, 50)),
                   p95_ms=float(np.percentile(timings, 95)),
                   detections=sum(len(f['detections']) for f in frames), frames_data=frames)
    (args.out / 'probe.json').write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: v for k, v in payload.items() if k != 'frames_data'}, indent=2))


if __name__ == '__main__':
    main()
