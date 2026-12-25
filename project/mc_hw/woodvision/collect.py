"""Collect native 128px wood images with robot scan and teacher geometry.

The teacher grid is used for label geometry and for choosing a general scan
trajectory.  The deployed detector uses RGB only; see detector.py.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import (COURSE_SEEDS, DATA_ROOT, EYE_HEIGHT, SPLIT_SEEDS, SEED_TO_SPLIT)
from .env import (frame_grid, frame_state, make_wood_env)
from .geometry import grid_offset_from_location, relative_logs


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def camera_override(no_op, yaw_total, pitch_total, repeat):
    a = dict(no_op)
    a['camera'] = np.array([float(pitch_total) / repeat, float(yaw_total) / repeat], dtype=np.float32)
    return a


def nearest_column(logs):
    """Nearest horizontal log column and its lowest block (teacher, data collection only)."""
    if not logs:
        return None
    best_key = None
    best = None
    for y, z, x, cx, cy, cz in logs:
        key = (cx * cx + cz * cz, cy)
        if best_key is None or key < best_key:
            best_key = key
            best = (y, z, x, cx, cy, cz)
    if best is None:
        return None
    y, z, x, cx, cy, cz = best
    # prefer the lowest log in that column: it is the trunk rather than a branch/leaf
    same = [p for p in logs if p[2] == x and p[1] == z]
    low = min(same, key=lambda p: p[0])
    return low


def action_to_json(a):
    out = {}
    for k, v in a.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer, np.floating)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def negative_policy_action(step, state, no_op, repeat, pitch_floor=85.0):
    """Look down and up at steep pitch to obtain real tree-free backgrounds.

    The first 20 recorded frames are ground/foliage/sky views; no tree is
    deliberately framed.  A small final ground sweep adds stone/dirt/flower
    textures.  Labels are still computed from the teacher grid, never assumed.
    """
    pitch = float(state['pitch'])
    if step == 0:
        return camera_override(no_op, 0.0, pitch_floor - pitch, repeat)
    if step < 10:
        return camera_override(no_op, -30.0, 0.0, repeat)
    if step == 10:
        return camera_override(no_op, 0.0, -pitch_floor - pitch, repeat)
    if step < 20:
        return camera_override(no_op, -30.0, 0.0, repeat)
    # final 10 frames: a ground-level sweep; only the tree-free subset is used
    if step == 20:
        return camera_override(no_op, 0.0, 55.0 - pitch, repeat)
    return camera_override(no_op, -30.0, 0.0, repeat)


def build_policy_action(step, state, logs, no_op, repeat, phase_frames=(20, 25, 15)):
    """A general trajectory independent of the seed.

    Phase 1: approach the nearest visible teacher log column.
    Phase 2: a 15-degree yaw sweep around the current position.
    Phase 3: look down/up for real ground/foliage/background frames.
    """
    yaw = float(state['yaw'])
    pitch = float(state['pitch'])
    if step < phase_frames[0]:
        target = nearest_column(logs)
        if target is None:
            return camera_override(no_op, -30.0, 0.0, repeat)
        y, z, x, cx, cy, cz = target
        horiz = math.hypot(cx, cz)
        tyaw = math.degrees(math.atan2(-cx, cz))
        tpitch = math.degrees(math.atan2(EYE_HEIGHT - cy, max(horiz, 1e-3)))
        dyaw = wrap180(tyaw - yaw)
        dpitch = tpitch - pitch
        if abs(dyaw) > 12.0 or abs(dpitch) > 10.0:
            return camera_override(no_op, max(-60.0, min(60.0, dyaw)),
                                   max(-30.0, min(30.0, dpitch)), repeat)
        if horiz > 2.6:
            a = dict(no_op)
            a['forward'] = 1
            a['camera'] = np.array([max(-30.0, min(30.0, dpitch)) / repeat, 0.0],
                                   dtype=np.float32)
            return a
        return camera_override(no_op, -15.0, 0.0, repeat)
    elif step < sum(phase_frames[:2]):
        # sweep 360 degrees; settle the pitch to eye level over the first few frames
        j = step - phase_frames[0]
        if j == 0:
            return camera_override(no_op, 0.0, max(-30.0, min(30.0, -pitch)), repeat)
        return camera_override(no_op, -15.0, 0.0, repeat)
    else:
        j = step - sum(phase_frames[:2])
        if j < 5:
            return camera_override(no_op, 0.0, 15.0, repeat)
        elif j < 10:
            return camera_override(no_op, 0.0, -15.0, repeat)
        elif j < 14:
            return camera_override(no_op, 30.0, 0.0, repeat)
        else:
            a = dict(no_op)
            a['back'] = 1
            return a


def collect_one(seed, split, ticks=480, repeat=8, out_root=DATA_ROOT, resolution=(128, 128),
                episode=0, policy='positive'):
    if seed in COURSE_SEEDS:
        raise ValueError(f'course evaluation seed {seed} is forbidden for collection')
    if SPLIT_SEEDS and SEED_TO_SPLIT.get(int(seed)) != split:
        raise ValueError(f'seed {seed} belongs to {SEED_TO_SPLIT.get(int(seed))}, not {split}')
    if policy not in ('positive', 'negative'):
        raise ValueError('policy must be positive or negative')
    out_root = Path(out_root)
    image_dir = out_root / 'images' / split
    raw_dir = out_root / 'raw'
    image_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    n_frames = int(ticks) // int(repeat)
    if n_frames < 3:
        raise ValueError('ticks/repeat must produce at least 3 frames')
    env = make_wood_env(seed, action_repeat=repeat, resolution=resolution)
    no_op = None
    images = []
    grids = []
    offsets = []
    states = []
    rays = []
    actions = []
    ticks_seen = []
    try:
        obs = env.reset()
        no_op = env.action_space.no_op()
        start = time.monotonic()
        for i in range(n_frames):
            if i > 0:
                state = frame_state(obs)
                g = frame_grid(obs)
                px, py, pz = state['x'], state['y'], state['z']
                off = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz])
                if policy == 'negative':
                    a = negative_policy_action(i - 1, state, no_op, repeat)
                else:
                    logs = relative_logs(g, off)
                    a = build_policy_action(i - 1, state, logs, no_op, repeat)
                obs, _, done, info = env.step(a)
                if done:
                    # keep the collected segment but never lie about a reset frame
                    break
            else:
                info = {}
            state = frame_state(obs)
            g = frame_grid(obs)
            px, py, pz = state['x'], state['y'], state['z']
            off = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz])
            tick = int(info.get('survival_steps', i * repeat))
            images.append(np.asarray(obs['pov']).copy())
            grids.append(g.copy())
            offsets.append(off.copy())
            states.append([state['yaw'], state['pitch'], state['x'], state['y'], state['z']])
            rays.append(np.asarray(obs.get('priv_ray', np.zeros(3)), dtype=np.float32))
            if i > 0:
                actions.append(action_to_json(a))
            ticks_seen.append(tick)
            if (i + 1) % 10 == 0:
                print(f'COLLECT seed={seed} split={split} policy={policy} frame={i+1}/{n_frames} '
                      f'tick={tick} elapsed={time.monotonic()-start:.1f}s', flush=True)
        meta = dict(seed=int(seed), episode=int(episode), split=split, policy=policy,
                    n_frames=len(images), ticks_per_decision=int(repeat),
                    ticks=ticks_seen, actions=actions, source='local Minecraft via MineRL',
                    note='Teacher geometry copied to raw/*.npz for label generation; no teacher at inference.')
        # images and raw geometry
        frame_ids = []
        for i, (im, tick) in enumerate(zip(images, ticks_seen)):
            fid = f's{seed}_e{episode}_t{int(tick):04d}'
            frame_ids.append(fid)
            Image.fromarray(im).save(image_dir / f'{fid}.png')
        stem = f'{seed}_e{episode}'
        np.savez_compressed(raw_dir / f'{stem}.npz', grid=np.stack(grids),
                            grid_offset=np.stack(offsets), state=np.asarray(states, dtype=np.float32),
                            ray=np.stack(rays), image=np.stack(images))
        meta['frames'] = [dict(id=fid, image=f'images/{split}/{fid}.png', index=i,
                               tick=int(tick)) for i, (fid, tick) in enumerate(zip(frame_ids, ticks_seen))]
        (raw_dir / f'{stem}.json').write_text(json.dumps(meta, indent=2))
        print('COLLECT_COMPLETE', seed, split, policy, len(images), raw_dir / f'{stem}.npz', flush=True)
        return meta
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split', choices=('train', 'cal', 'test', 'closed_loop'), required=True)
    ap.add_argument('--ticks', type=int, default=480)
    ap.add_argument('--repeat', type=int, default=8)
    ap.add_argument('--out', type=Path, default=DATA_ROOT)
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--policy', choices=('positive', 'negative'), default='positive')
    args = ap.parse_args()
    collect_one(args.seed, args.split, args.ticks, args.repeat, args.out,
                episode=args.episode, policy=args.policy)


if __name__ == '__main__':
    main()
