"""Collect continuous hard-background scans on new non-course maps.

Map split: 9420 train; 9421/9422 calibration; 9423/9424 test.
Uses the controlled drop/level/flower/birch/stone/hill terrain of collect_edges,
but records continuous rotating camera scans with no animals and no labels.
"""
import argparse
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HUNT = HERE.parents[1]
sys.path.insert(0, str(HUNT))
from hunt_probe import guard  # noqa: E402
from collect_flock import arena  # noqa: E402
from collect_edges import layout  # noqa: E402

OUT = HERE / 'local_yolo02_bg'
TRAIN = (9420,)
CAL = (9421, 9422)
TEST = (9423, 9424)
SPLIT = {**{s: 'train' for s in TRAIN}, **{s: 'cal' for s in CAL}, **{s: 'test' for s in TEST}}
BANDS = ('drop', 'level', 'flower', 'birch', 'stone', 'hill')


def main_worker(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    OUT.mkdir(exist_ok=True)
    blocks, poses = layout(seed)
    env = arena(seed, custom_blocks=blocks, resolution=128)
    frames, fseq, fgroup, ftick, fmap, fsplit = [], [], [], [], [], []
    rng = np.random.default_rng(seed + 9001)

    def step(cmd=''):
        action = env.action_space.no_op()
        if cmd:
            action['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'), np.uint8)
        obs, _, done, _ = env.step(action)
        assert not done and obs['pov'].shape == (128, 128, 3)
        return obs

    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        for _ in range(32):
            step()
        by_band = {b: [(i, p) for i, p in enumerate(poses) if p[0] == b] for b in BANDS}
        si = 0
        for band in BANDS:
            pool = by_band[band]
            for pick in (len(pool) // 3, 2 * len(pool) // 3):
                i, p = pool[pick]
                _, x, z, yaw0, pitch0, dz = p
                seq = f'{seed}:{si:03d}:hardbg:{band}'
                step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw0:.3f} {pitch0:.3f}')
                for _ in range(6):
                    obs = step()
                # continuous scan: 30 frames at the 4-tick decision cadence
                phase = rng.uniform(0, 2 * math.pi)
                for t in range(30):
                    a = 2 * math.pi * t / 30 + phase
                    yaw = yaw0 + 18 * math.sin(a)
                    pitch = float(np.clip(pitch0 + 6 * math.sin(a + .7), -45, 45))
                    step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.3f} {pitch:.3f}')
                    for _ in range(4):
                        obs = step()
                    frames.append(obs['pov'].copy())
                    fseq.append(seq)
                    fgroup.append(band)
                    ftick.append(t * 4)
                    fmap.append(seed)
                    fsplit.append(SPLIT[seed])
                si += 1
        assert len(frames) == len(set(im.tobytes() for im in frames))
        np.savez_compressed(OUT / f'{seed}.npz', pov=np.stack(frames),
                            frame_sequence=np.array(fseq), frame_group=np.array(fgroup),
                            frame_tick=np.array(ftick), frame_map=np.array(fmap),
                            frame_split=np.array(fsplit))
        meta = dict(seed=seed, split=SPLIT[seed], frames=len(frames), groups=dict(Counter(fgroup)),
                    sequences=si, source_poses=len(poses), bands=list(BANDS),
                    note='continuous 30-frame rotating scans over controlled hard terrain; no animals')
        (OUT / f'{seed}.json').write_text(__import__('json').dumps(meta, indent=2))
        print('SAVED', seed, SPLIT[seed], len(frames), 'frames', si, 'scans', dict(Counter(fgroup)), flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, choices=tuple(SPLIT))
    p.add_argument('--maps', type=int, nargs='*', choices=tuple(SPLIT))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.worker:
        main_worker(args.worker)
    else:
        seeds = args.maps if args.maps else tuple(SPLIT)
        for seed in seeds:
            if (OUT / f'{seed}.npz').exists():
                print('EXISTS', seed, flush=True)
                continue
            guard()
            print('START', seed, round(shutil.disk_usage('/mnt/c').free / 2**30, 2), flush=True)
            subprocess.run(['xvfb-run', '-a', sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(seed)], check=True)
            guard()
            print('CLOSED', seed, flush=True)


if __name__ == '__main__':
    main()
