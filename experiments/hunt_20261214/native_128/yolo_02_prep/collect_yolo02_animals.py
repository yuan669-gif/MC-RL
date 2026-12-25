"""Collect non-course, six-class MineRL sequences for YOLO 02.

Map split (whole-map; no sequence crosses sets):
  9410,9411 train; 9412,9413 calibration; 9414,9415 independent test.
Each map contains normal near/far, close, hit, black-sheep, group-wolf and
other-species sequences.  No course/field maps are used.  Masks come only from
before/after difference, not from any detector.

Output is a frame/object relational NPZ per map: an image is stored once, and a
frame may contain multiple wolf objects for group contexts.
"""
import argparse
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
HUNT = HERE.parents[1]
sys.path.insert(0, str(HUNT))
from hunt_probe import guard  # noqa: E402
from collect_flock import arena  # noqa: E402
from collect_native import terrain  # noqa: E402
from resolution_pairs import difference  # noqa: E402

OUT = HERE / 'local_yolo02'
TRAIN = (9410, 9411)
CAL = (9412, 9413)
TEST = (9414, 9415)
SPLIT = {**{s: 'train' for s in TRAIN}, **{s: 'cal' for s in CAL}, **{s: 'test' for s in TEST}}
TARGETS = ('cow', 'pig', 'sheep', 'chicken', 'wolf')
# The local MineRL server is Minecraft 1.11.2.  Goat/fox/camel/parrot do not
# exist there (they can still appear in public held-out data).  Use species
# supported by 1.11.2 for local controlled maps.
OTHER_SPECIES = ('horse', 'donkey', 'llama', 'rabbit', 'creeper', 'spider',
                 'enderman', 'slime')
HEIGHT = dict(cow=1.4, pig=.9, sheep=1.3, chicken=.7, wolf=.85, horse=1.6,
              donkey=1.6, llama=1.9, rabbit=.5, creeper=1.7, spider=.9,
              enderman=2.9, slime=.5)
EYE = 1.62


def schedule(seed):
    rng = np.random.default_rng(seed + 7001)
    seqs = []
    for cls in TARGETS:
        for j in range(8):
            near = j % 2 == 0
            if cls == 'chicken':
                d = rng.uniform(1.6, 2.6) if near else rng.uniform(3.5, 5.5)
            elif cls == 'wolf':
                d = rng.uniform(2.0, 3.5) if near else rng.uniform(5.0, 7.5)
            else:
                d = rng.uniform(2.0, 3.8) if near else rng.uniform(5.2, 8.0)
            seqs.append(dict(kind='single', species=cls, group='normal_near' if near else 'normal_far',
                             distance=float(d), hit=False, color=0, offset=float(rng.uniform(-18, 18))))
        for j in range(4):
            if cls == 'cow' or cls == 'pig' or cls == 'sheep':
                d = rng.uniform(1.25, 1.8)
            elif cls == 'chicken':
                d = rng.uniform(.95, 1.5)
            else:
                d = rng.uniform(1.25, 1.8)
            seqs.append(dict(kind='single', species=cls, group='close', distance=float(d),
                             hit=False, color=0, offset=0.))
        for j in range(3):
            d = rng.uniform(2.0, 2.6)
            seqs.append(dict(kind='single', species=cls, group='hit', distance=float(d),
                             hit=True, color=0, offset=0.))
    for j in range(4):
        d = float(rng.uniform(2.0, 3.4) if j % 2 == 0 else rng.uniform(4.2, 6.0))
        seqs.append(dict(kind='single', species='sheep', group='black_sheep', distance=d,
                         hit=False, color=15, offset=float(rng.uniform(-15, 15))))
    for j in range(2):
        d = float(rng.uniform(2.0, 2.6))
        seqs.append(dict(kind='single', species='sheep', group='black_sheep_hit', distance=d,
                         hit=True, color=15, offset=0.))
    group_plan = (
        (2, [-18, 18], [3.2, 3.8]),
        (2, [-20, 20], [3.4, 4.0]),
        (3, [-25, 0, 25], [3.6, 4.2, 3.9]),
        (3, [-25, 0, 25], [3.9, 4.4, 3.6]),
        (4, [-24, -8, 8, 24], [4.1, 4.6, 4.3, 4.8]),
        (2, [-16, 16], [3.6, 4.0]),
    )
    for n, offsets, dists in group_plan:
        base = float(rng.uniform(0, 360))
        seqs.append(dict(kind='group_wolf', species='wolf', group='group_wolf',
                         distance=list(dists), hit=False, color=0, offset=0.,
                         group_angles=offsets, group_base=base))
    for sp in OTHER_SPECIES:
        for j in range(2):
            if sp in ('rabbit', 'spider', 'slime'):
                d = float(rng.uniform(1.5, 2.6) if j % 2 == 0 else rng.uniform(3.0, 4.6))
            else:
                d = float(rng.uniform(2.0, 4.0) if j % 2 == 0 else rng.uniform(5.0, 8.0))
            seqs.append(dict(kind='single', species='other', source_species=sp, group='other',
                             distance=d, hit=False, color=0, offset=float(rng.uniform(-15, 15))))
    return seqs


def raw_difference(before, image, after):
    a, b, c = [x.astype(np.int16) for x in (before, image, after)]
    changed = np.minimum(abs(b - a).max(2), abs(b - c).max(2))
    return (changed >= 18) & (abs(a - c).max(2) <= 10)


def group_components(before, image, after, expected, margin=1):
    raw = raw_difference(before, image, after)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(raw.astype(np.uint8))
    comps = []
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if area < 8:
            continue
        cx, cy = centers[j]
        if not (.10 * 128 <= cx <= .90 * 128 and .12 * 128 <= cy <= .88 * 128):
            continue
        if x <= 0 or y <= 0 or x + w >= 128 or y + h >= 128:
            # A group member clipped at an edge can still be labelled, but does
            # not provide a full instance mask.  Skip it.
            continue
        comps.append((float(area), x, y, w, h, j))
    comps.sort(reverse=True)
    if len(comps) < expected:
        return None, len(comps)
    chosen = comps[:expected]
    masks = []
    for area, x, y, w, h, j in chosen:
        m = labels == j
        masks.append(m)
    return masks, len(comps)


def nbt(species, color, source_species=None):
    kind = source_species if species == 'other' else species
    base = '{NoAI:1b,NoGravity:1b,Silent:1b,Tags:["y02"]'
    if kind == 'sheep':
        base += f',Color:{color}b'
    if species == 'other' and source_species in ('skeleton', 'zombie'):
        base += ',Invulnerable:1b'
    return base + '}'


def main_worker(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    OUT.mkdir(exist_ok=True)
    env = arena(seed, resolution=128, custom_blocks=tuple(terrain(seed)))
    frames, fseq, fgroup, ftick, fmap, fsplit = [], [], [], [], [], []
    obj_frame, obj_species, obj_group, obj_mask, obj_box = [], [], [], [], []
    logs = []
    failures = Counter()

    def step(cmd='', hit=0):
        action = env.action_space.no_op()
        if cmd:
            action['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'), np.uint8)
        action['attack'] = hit
        obs, _, done, _ = env.step(action)
        assert not done and obs['pov'].shape == (128, 128, 3)
        return obs['pov'].copy()

    def settle(n):
        return np.median(np.stack([step() for _ in range(n)]), axis=0).astype(np.uint8)

    def add_frame(image, seq, group, tick, objects):
        fi = len(frames)
        frames.append(image)
        fseq.append(seq)
        fgroup.append(group)
        ftick.append(int(tick))
        fmap.append(seed)
        fsplit.append(SPLIT[seed])
        for sp, m in objects:
            # np.where returns (row, column) = (y, x).  Do not swap this again:
            # the 9410-9415 original files stored x/y reversed for static frames.
            y, x = np.where(m)
            if len(y) < 8:
                continue
            obj_frame.append(fi)
            obj_species.append(sp)
            obj_group.append(group)
            obj_mask.append(m)
            obj_box.append([int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)])

    def remove():
        step('/tp @e[tag=y02] 0 -100 0')

    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        settle(35)
        seqs = schedule(seed)
        for si, seq in enumerate(seqs):
            group = seq['group']
            if seq['kind'] == 'single':
                sp = seq['species']
                sp_kind = seq.get('source_species') if sp == 'other' else sp
                h = HEIGHT.get(sp_kind, 1.0)
                d = seq['distance']
                yaw = float(np.random.default_rng(seed * 100000 + si).uniform(0, 360))
                angle = yaw + seq['offset']
                rad = math.radians(angle)
                x, z = .5 - math.sin(rad) * d, .5 + math.cos(rad) * d
                pitch = math.degrees(math.atan2(EYE - h / 2, d)) + float(np.random.default_rng(seed * 100000 + si + 1).uniform(-2, 2))
                step(f'/tp @p 0.5 64 0.5 {yaw:.3f} {pitch:.3f}')
                before = settle(7)
                step(f'/summon minecraft:{sp_kind} {x:.3f} 64 {z:.3f} ' + nbt(sp, seq['color'], seq.get('source_species')))
                frame0 = settle(9)
                recs = [(0, frame0)]
                if seq['hit']:
                    for t in range(1, 13):
                        image = step(hit=int(t == 1))
                        if t in (1, 3, 6, 9, 12):
                            recs.append((t, image))
                remove()
                after = settle(8)
                ok = []
                for tick, image in recs:
                    mask = difference(before, image, after)
                    if mask.sum() < 10 or mask.sum() > 9500:
                        failures['mask'] += 1
                        continue
                    ok.append((tick, image, mask))
                if not ok:
                    failures['no_mask'] += 1
                    logs.append(dict(seq=si, group=group, species=sp, skip='no_mask'))
                    continue
                source = seq.get('source_species', sp)
                for tick, image, mask in ok:
                    add_frame(image, f'{seed}:{si:03d}:{group}:{source}', group, tick,
                              [('other' if sp == 'other' else sp, mask)])
                logs.append(dict(seq=si, group=group, species=sp, source=source,
                                 labels=len(ok), distance=d, color=seq['color']))
            elif seq['kind'] == 'group_wolf':
                n = len(seq['group_angles'])
                base = seq['group_base']
                step(f'/tp @p 0.5 64 0.5 {base:.3f} {math.degrees(math.atan2(EYE - .85, 3.8)):.3f}')
                before = settle(7)
                for j, (offset, d) in enumerate(zip(seq['group_angles'], seq['distance'])):
                    ang = math.radians(base + offset)
                    x, z = .5 - math.sin(ang) * d, .5 + math.cos(ang) * d
                    step(f'/summon minecraft:wolf {x:.3f} 64 {z:.3f} ' + nbt('wolf', 0))
                frame0 = settle(12)
                remove()
                after = settle(8)
                masks, ncomp = group_components(before, frame0, after, n)
                if masks is None:
                    failures['group_components'] += 1
                    logs.append(dict(seq=si, group=group, species='wolf', skip='components',
                                     n=n, components=ncomp))
                    continue
                add_frame(frame0, f'{seed}:{si:03d}:group_wolf:{n}', group, 0,
                          [('wolf', m) for m in masks])
                logs.append(dict(seq=si, group=group, species='wolf', labels=n, components=ncomp))
    finally:
        env.close()
    if not frames:
        raise RuntimeError('no frames collected')
    obj_mask = np.stack(obj_mask)
    np.savez_compressed(OUT / f'{seed}.npz', pov=np.stack(frames),
                        frame_sequence=np.array(fseq), frame_group=np.array(fgroup),
                        frame_tick=np.array(ftick), frame_map=np.array(fmap),
                        frame_split=np.array(fsplit),
                        object_frame=np.array(obj_frame), object_species=np.array(obj_species),
                        object_group=np.array(obj_group), object_mask=obj_mask,
                        object_box=np.array(obj_box))
    meta = dict(seed=seed, split=SPLIT[seed], frames=len(frames), objects=len(obj_frame),
                sequences=len(seqs), groups=dict(Counter(fgroup)),
                species=dict(Counter(obj_species)), failures=dict(failures),
                other_species=list(OTHER_SPECIES), schedule=logs,
                note='non-course controlled map; masks from before/after RGB difference; no detector labels')
    (OUT / f'{seed}.json').write_text(__import__('json').dumps(meta, indent=2))
    print('SAVED', seed, SPLIT[seed], len(frames), 'frames', len(obj_frame), 'objects', dict(Counter(obj_species)),
          dict(failures), flush=True)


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
            import subprocess
            subprocess.run(['xvfb-run', '-a', sys.executable, '-u', __file__, '--worker', str(seed)], check=True)
            guard()
            print('CLOSED', seed, flush=True)


if __name__ == '__main__':
    main()
