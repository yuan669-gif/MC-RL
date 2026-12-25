"""Collect non-course controlled 128px YOLO 03 first-batch scenes.

Pure water/other backgrounds are captured first with mob spawning disabled and
before any summon.  Animal labels come from before/after RGB difference at
three camera poses, never from a detector.  New maps: 9860-9871 (7/2/3 split).
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(RUN / 'src'))

from collect_flock import arena  # noqa: E402
from hunt_probe import guard  # noqa: E402
from water_filter import blue_mask  # noqa: E402
from survive_day.survive_specs import require_java8  # noqa: E402

OUT = RUN / 'data' / 'new'
TRAIN = (9860, 9861, 9862, 9863, 9864, 9865, 9866)
CAL = (9867, 9868)
TEST = (9869, 9870, 9871)
SEEDS = TRAIN + CAL + TEST
SPLIT = {**{s: 'train' for s in TRAIN}, **{s: 'cal' for s in CAL}, **{s: 'test' for s in TEST}}
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
C = {k: i for i, k in enumerate(CLASSES)}
# exact first-batch composition (all new; existing YOLO 02 pools remain separately available)
TARGET = {
    'train': dict(water_empty=480, other_empty=240, water_prey=240, land_prey=150, wolf_other=90),
    'cal': dict(water_empty=160, other_empty=80, water_prey=80, land_prey=50, wolf_other=30),
    'test': dict(water_empty=160, other_empty=80, water_prey=80, land_prey=50, wolf_other=30),
}
# Background capture is deliberately generous; final selected counts follow TARGET.
OTHER_SPECIES = ('horse', 'donkey', 'llama', 'rabbit', 'creeper', 'spider', 'enderman', 'slime')
HEIGHT = dict(cow=1.4, pig=.9, sheep=1.3, chicken=.7, wolf=.85, horse=1.6,
              donkey=1.6, llama=1.9, rabbit=.5, creeper=1.7, spider=.9, enderman=2.9, slime=.5)
EYE = 1.62


def nbt(kind, y):
    return '{' + ('NoAI:1b,' if kind != 'slime' else '') + \
        'NoGravity:1b,Silent:1b,Tags:["y03"]}'


def _int_dist(total, n):
    base, rem = divmod(int(total), int(n))
    return [base + (1 if i < rem else 0) for i in range(n)]


def water_blocks():
    # A wide shallow pond on the +Z side; default arena also adds its own pond,
    # birch trees, flowers, dirt and sand.  Keep the player's central land and
    # add a one-block stone observation point in the pond for water-dominant
    # backgrounds.
    return ('<DrawCuboid x1="-10" y1="63" z1="4" x2="10" y2="63" z2="14" type="water"/>'
            '<DrawCuboid x1="-10" y1="63" z1="3" x2="10" y2="63" z2="3" type="sand"/>'
            '<DrawCuboid x1="0" y1="63" z1="7" x2="0" y2="63" z2="7" type="stone"/>')


def difference_mask(before, image, after, max_area=7000, max_dim=118):
    """128px paired-render label.  Reject moving-water backgrounds and outliers."""
    a, b, c = [np.asarray(x, dtype=np.int16) for x in (before, image, after)]
    noise = np.max(np.abs(a - c), axis=2)
    change = np.minimum(np.max(np.abs(a - b), axis=2), np.max(np.abs(b - c), axis=2))
    raw = ((change >= 18) & (noise <= 10)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    if n <= 1:
        return None, dict(reason='no_component')
    good = []
    for j in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[j]]
        if area < 8 or area > max_area or w > max_dim or h > max_dim:
            continue
        good.append((area, j, x, y, w, h))
    if not good:
        return None, dict(reason='size')
    area, j, x, y, w, h = max(good)
    mask = np.zeros_like(raw, dtype=bool)
    pad = max(2, max(w, h) // 12)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(128, x + w + pad), min(128, y + h + pad)
    mask[y1:y2, x1:x2] = raw[y1:y2, x1:x2].astype(bool)
    ys, xs = np.where(mask)
    if len(xs) < 8:
        return None, dict(reason='empty')
    return mask, dict(area=int(mask.sum()), box=[int(xs.min()), int(ys.min()),
                                                 int(xs.max() + 1), int(ys.max() + 1)],
                      background_changed_pixels=int((noise > 10).sum()))


def pose_for(px, pz, ax, az, ay, height):
    dx, dz = ax - px, az - pz
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = max(math.hypot(dx, dz), 1e-3)
    center_y = ay + height / 2.0
    pitch = math.degrees(math.atan2(64 + EYE - center_y, horiz))
    return yaw, pitch


def data_pose_seed(seed, index):
    rng = np.random.default_rng(seed * 100003 + index)
    return rng


def collect_seed(seed, out=OUT):
    if seed not in SPLIT:
        raise ValueError(seed)
    from survive_day.survive_specs import require_java8
    require_java8()
    out.mkdir(parents=True, exist_ok=True)
    split = SPLIT[seed]
    target = {k: round(v) for k, v in TARGET[split].items()}
    maps = {'train': TRAIN, 'cal': CAL, 'test': TEST}[split]
    n_maps = len(maps)
    idx = maps.index(seed)
    # per-map quotas, split exactly across maps
    per = {k: _int_dist(target[k], n_maps)[idx] for k in target}
    env = arena(seed, extra_blocks=(water_blocks(),), resolution=128)
    frames, fids, fseq, fgroup, fsplit, ftick, fmap = [], [], [], [], [], [], []
    frole, fsource, freview, fwater = [], [], [], []
    obj_frame, obj_species, obj_group, obj_mask, obj_box = [], [], [], [], []
    rng = np.random.default_rng(seed + 3300)
    seq_counter = 0
    seen = set()

    def step(cmd=''):
        a = env.action_space.no_op()
        if cmd:
            a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'), np.uint8)
        obs, _, done, _ = env.step(a)
        if done:
            raise RuntimeError('scene ended')
        return obs['pov'].copy()

    def set_pose(px, pz, yaw, pitch, settle=1):
        step(f'/tp @p {px:.3f} 64 {pz:.3f} {yaw:.3f} {pitch:.3f}')
        for _ in range(settle):
            step()

    def add_frame(im, group, sequence, tick, objects=(), role='background', review='controlled_empty'):
        fi = len(frames)
        fid = f'{seed}:{group}:{sequence}:{tick}'
        frames.append(im)
        fids.append(fid)
        fseq.append(sequence)
        fgroup.append(group)
        fsplit.append(split)
        ftick.append(int(tick))
        fmap.append(seed)
        frole.append(role)
        fsource.append('controlled_water_arena')
        freview.append(review)
        fwater.append(float(blue_mask(im).mean()))
        for sp, m in objects:
            y, x = np.where(m)
            if len(x) < 8:
                continue
            obj_frame.append(fi)
            obj_species.append(sp)
            obj_group.append(group)
            obj_mask.append(m.astype(bool))
            obj_box.append([int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)])

    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        for _ in range(24):
            step()
        # ---- backgrounds first; no summon has happened yet ----
        bg_images = []
        positions = ((0.5, 0.5), (0.5, 2.0), (-2.0, 0.5), (2.0, 0.5), (0.5, 7.5))
        for pi, (px, pz) in enumerate(positions):
            for yi, yaw in enumerate(range(0, 360, 45)):
                for pii, pitch in enumerate((10, 25, 40, 55)):
                    set_pose(px, pz, yaw, pitch, settle=2)
                    im = step()
                    h = hashlib.sha256(im.tobytes()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    # retain only the selected count later; use temporary background records
                    bg_images.append(dict(image=im, map=seed, split=split, pose=(px, pz, yaw, pitch),
                                         h=h))
        # select top-water / bottom-water for this map according to quotas
        bg_images.sort(key=lambda r: float(blue_mask(r['image']).mean()), reverse=True)
        water_n = per['water_empty']
        other_n = per['other_empty']
        if water_n + other_n > len(bg_images):
            raise RuntimeError(f'not enough backgrounds on {seed}: {len(bg_images)}')
        chosen_water = bg_images[:water_n]
        chosen_other = bg_images[-(other_n):] if other_n else []
        # If quotas cover everything, keep disjointness by taking from the middle.
        used = {id(r) for r in chosen_water}
        if any(id(r) in used for r in chosen_other):
            chosen_other = [r for r in bg_images if id(r) not in used][:other_n]
        for i, r in enumerate(chosen_water):
            add_frame(r['image'], 'water_empty', f'{seed}:bgw:{i:03d}', i * 4)
        for i, r in enumerate(chosen_other):
            add_frame(r['image'], 'other_empty', f'{seed}:bgo:{i:03d}', i * 4)
        print(f'BACKGROUNDS {seed} {split} available={len(bg_images)} water={len(chosen_water)} other={len(chosen_other)}', flush=True)

        # ---- animal scenes after all pure backgrounds ----
        def sequence(kind, group, wanted_frames):
            nonlocal seq_counter
            made = 0
            attempts = 0
            while made < wanted_frames:
                attempts += 1
                if attempts > 80:
                    raise RuntimeError(f'{seed} {group}: only {made}/{wanted_frames} animal frames')
                seq_counter += 1
                if kind == 'water':
                    in_water = (seq_counter % 2 == 0)
                    species = ('cow', 'pig', 'sheep', 'chicken')[(seq_counter + seed) % 4]
                    source_species = species
                    ay = 63.0 if in_water else 64.0
                    az = float(rng.uniform(4.5, 6.2)) if in_water else 3.45
                    ax = float(rng.uniform(-4.5, 4.5))
                    px, pz = (0.5, 2.5) if in_water else (0.5, 1.2)
                elif kind == 'land':
                    species = ('cow', 'pig', 'sheep', 'chicken')[(seq_counter + seed) % 4]
                    source_species = species
                    ay = 64.0
                    ax = float(rng.uniform(-4.2, 4.2))
                    az = float(rng.uniform(-2.5, 2.0))
                    px, pz = 0.5, 0.5
                else:
                    if seq_counter % 2:
                        species, source_species = 'wolf', 'wolf'
                    else:
                        species, source_species = 'other', OTHER_SPECIES[(seq_counter + seed) % len(OTHER_SPECIES)]
                    ay = 64.0
                    ax = float(rng.uniform(-4.2, 4.2))
                    az = float(rng.uniform(-2.5, 2.0))
                    px, pz = 0.5, 0.5
                h = HEIGHT.get(source_species, 1.0)
                yaw, pitch = pose_for(px, pz, ax, az, ay, h)
                poses = [(yaw - 8, pitch - 2), (yaw, pitch), (yaw + 8, pitch + 2)]
                # The paired-render protocol for one summon: before[pose], image[pose], after[pose].
                before, image, after = [], [], []
                for py, pp in poses:
                    # put the player at the target position and look at the animal; capture an empty background
                    set_pose(px, pz, py, pp, settle=2)
                    before.append(step())
                step(f'/summon minecraft:{source_species} {ax:.3f} {ay:.3f} {az:.3f} {nbt(source_species, ay)}')
                for py, pp in poses:
                    set_pose(px, pz, py, pp, settle=1)
                    image.append(step())
                step('/tp @e[tag=y03] 0 -100 0')
                for py, pp in poses:
                    set_pose(px, pz, py, pp, settle=2)
                    after.append(step())
                for k, (py, pp) in enumerate(poses):
                    mask, info = difference_mask(before[k], image[k], after[k])
                    if mask is None:
                        continue
                    # Keep the animal pixel coherent; all labels are boxes from this mask.
                    add_frame(image[k], group, f'{seed}:{kind}:{seq_counter:03d}:{k}', k * 4,
                              [(species, mask)], role='animal', review='difference_mask')
                    made += 1
                    if made >= wanted_frames:
                        break
                # remove is done above; next sequence starts after stable background
            return made

        for group, kind, key in (('water_prey', 'water', 'water_prey'),
                                 ('land_prey', 'land', 'land_prey'),
                                 ('wolf_other', 'wolf_other', 'wolf_other')):
            got = sequence(kind, group, per[key])
            print(f'ANIMALS {seed} {split} {group} {got}/{per[key]}', flush=True)
    finally:
        env.close()

    obj_mask = np.stack(obj_mask) if obj_mask else np.zeros((0, 128, 128), dtype=bool)
    np.savez_compressed(out / f'{seed}.npz',
                        pov=np.stack(frames), frame_id=np.asarray(fids),
                        frame_sequence=np.asarray(fseq), frame_group=np.asarray(fgroup),
                        frame_split=np.asarray(fsplit), frame_tick=np.asarray(ftick),
                        frame_map=np.asarray(fmap), frame_role=np.asarray(frole),
                        frame_source=np.asarray(fsource), frame_review=np.asarray(freview),
                        frame_water_fraction=np.asarray(fwater, dtype=np.float32),
                        object_frame=np.asarray(obj_frame), object_species=np.asarray(obj_species),
                        object_group=np.asarray(obj_group), object_mask=obj_mask,
                        object_box=np.asarray(obj_box))
    meta = dict(seed=seed, split=split, frames=len(frames), objects=len(obj_frame),
                quotas=per, groups=dict(Counter(fgroup)),
                sources=dict(Counter(fsource)), review=dict(Counter(freview)),
                note='controlled water arena; pure backgrounds captured before any summon; '
                     'animal boxes from before/after RGB difference at three poses; no detector labels')
    (out / f'{seed}.json').write_text(json.dumps(meta, indent=2))
    print('SAVED', seed, split, len(frames), 'frames', len(obj_frame), 'objects', dict(Counter(fgroup)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('maps', nargs='*', type=int, choices=SEEDS)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    seeds = args.maps if args.maps else list(SEEDS)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        collect_seed(seeds[0])
        return
    for seed in seeds:
        if (OUT / f'{seed}.npz').exists():
            print('EXISTS', seed, flush=True)
            continue
        guard()
        print('START', seed, SPLIT[seed], round(shutil.disk_usage('/mnt/c').free / 2**30, 2), flush=True)
        subprocess.run(['xvfb-run', '-a', sys.executable, '-u', str(Path(__file__).resolve()),
                        str(seed), '--worker'], check=True)
        guard()
        print('CLOSED', seed, flush=True)


if __name__ == '__main__':
    main()
