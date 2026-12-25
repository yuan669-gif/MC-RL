"""Append short moving-target sequences to existing new-map animal files.

These are non-hit, AI-enabled single-target sequences (plus one black sheep
moving sequence).  They remain inside their map's existing train/cal/test split.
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
from collect_native import terrain  # noqa: E402
from resolution_pairs import difference  # noqa: E402

from collect_yolo02_animals import OUT as DATA, SPLIT, HEIGHT, EYE  # noqa: E402

OUT = DATA


def nbt_moving(species, color):
    base = '{Tags:["y02"],NoGravity:0b'
    if species == 'sheep':
        base += f',Color:{color}b'
    return base + '}'


def worker(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    path = OUT / f'{seed}.npz'
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(path)
    arrays = {k: z[k] for k in z.files}
    z.close()
    meta = __import__('json').loads((OUT / f'{seed}.json').read_text())
    if meta.get('moving'):
        print('MOVING EXISTS', seed, flush=True)
        return
    previous_frames = int(meta['frames'])
    self_split = SPLIT[seed]
    frames = [a for a in arrays['pov']]
    fseq = [str(a) for a in arrays['frame_sequence']]
    fgroup = [str(a) for a in arrays['frame_group']]
    ftick = [int(a) for a in arrays['frame_tick']]
    fmap = [int(a) for a in arrays['frame_map']]
    fsplit = [str(a) for a in arrays['frame_split']]
    obj_frame = [int(a) for a in arrays['object_frame']]
    obj_species = [str(a) for a in arrays['object_species']]
    obj_group = [str(a) for a in arrays['object_group']]
    obj_mask = [a for a in arrays['object_mask']]
    obj_box = [a for a in arrays['object_box']]
    failures = Counter()
    next_seq = int(meta['sequences'])
    env = arena(seed, resolution=128, custom_blocks=tuple(terrain(seed)))

    def step(cmd=''):
        a = env.action_space.no_op()
        if cmd:
            a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'), np.uint8)
        obs, _, done, _ = env.step(a)
        assert not done and obs['pov'].shape == (128, 128, 3)
        return obs['pov'].copy()

    def settle(n):
        return np.median(np.stack([step() for _ in range(n)]), axis=0).astype(np.uint8)

    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        settle(35)
        targets = [('cow', 0), ('pig', 0), ('sheep', 0), ('chicken', 0), ('wolf', 0),
                   ('sheep', 15)]
        for si, (sp, color) in enumerate(targets):
            for rep in range(2):
                h = HEIGHT.get(sp, 1.0)
                seed_rng = np.random.default_rng(seed * 200000 + si * 17 + rep)
                d = float(seed_rng.uniform(2.4, 4.2) if sp != 'chicken' else seed_rng.uniform(1.8, 3.0))
                yaw = float(seed_rng.uniform(0, 360))
                rad = math.radians(yaw)
                x, z = .5 - math.sin(rad) * d, .5 + math.cos(rad) * d
                pitch = math.degrees(math.atan2(EYE - h / 2, d))
                step(f'/tp @p 0.5 64 0.5 {yaw:.3f} {pitch:.3f}')
                before = settle(7)
                step(f'/summon minecraft:{sp} {x:.3f} 64 {z:.3f} ' + nbt_moving(sp, color))
                frame0 = settle(9)
                recs = [(0, frame0)]
                for t in range(1, 49):
                    image = step()
                    if t % 3 == 0:
                        recs.append((t, image))
                step('/tp @e[tag=y02] 0 -100 0')
                after = settle(8)
                seq = f'{seed}:{next_seq:03d}:moving:{sp}'
                next_seq += 1
                kept = 0
                for tick, image in recs:
                    mask = difference(before, image, after)
                    if mask.sum() < 10 or mask.sum() > 9500:
                        failures['mask'] += 1
                        continue
                    fi = len(frames)
                    frames.append(image)
                    fseq.append(seq)
                    fgroup.append('moving')
                    ftick.append(int(tick))
                    fmap.append(seed)
                    fsplit.append(self_split)
                    obj_frame.append(fi)
                    obj_species.append(sp)
                    obj_group.append('moving')
                    obj_mask.append(mask)
                    yy, xx = np.where(mask)
                    obj_box.append([int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)])
                    kept += 1
                meta['schedule'].append(dict(seq=next_seq - 1, group='moving', species=sp,
                                              labels=kept, distance=d, color=color, source=sp))
                print('MOVE', seed, sp, color, 'kept', kept, flush=True)
    finally:
        env.close()
    arrays.update(
        pov=np.stack(frames), frame_sequence=np.array(fseq), frame_group=np.array(fgroup),
        frame_tick=np.array(ftick), frame_map=np.array(fmap), frame_split=np.array(fsplit),
        object_frame=np.array(obj_frame), object_species=np.array(obj_species),
        object_group=np.array(obj_group), object_mask=np.stack(obj_mask), object_box=np.array(obj_box))
    np.savez_compressed(path, **arrays)
    meta['frames'] = len(frames)
    meta['objects'] = len(obj_frame)
    meta['sequences'] = next_seq
    meta['groups'] = dict(Counter(fgroup))
    meta['species'] = dict(Counter(obj_species))
    meta['failures'] = dict(failures)
    meta['moving'] = dict(frames=len(frames) - previous_frames, sequences=len(targets) * 2)
    (OUT / f'{seed}.json').write_text(__import__('json').dumps(meta, indent=2))
    print('APPENDED', seed, self_split, 'frames', len(frames), 'objects', len(obj_frame),
          'moving failures', dict(failures), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, choices=tuple(SPLIT))
    p.add_argument('--maps', type=int, nargs='*', choices=tuple(SPLIT))
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        for seed in (args.maps if args.maps else tuple(SPLIT)):
            guard()
            print('START-MOVING', seed, round(shutil.disk_usage('/mnt/c').free / 2**30, 2), flush=True)
            subprocess.run(['xvfb-run', '-a', sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(seed)], check=True)
            guard()


if __name__ == '__main__':
    main()
