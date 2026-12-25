"""Fixed YOLO 02 data pools, training sampler and calibration/test evaluation sets."""
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PUB = HERE / 'public6_fixed'
LOC = HERE / 'local_yolo02_fixed'
LOCBG = HERE / 'local_yolo02_bg'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
C = {k: i for i, k in enumerate(CLASSES)}
PREY = (0, 1, 2, 3)
WOLF = 4
OTHER = 5
TRAIN_LOCAL = (9410, 9411)
TRAIN_BG = (9420,)
CAL_LOCAL = (9412, 9413)
CAL_BG = (9421, 9422)
TEST_LOCAL = (9414, 9415)
TEST_BG = (9423, 9424)
OLD_TRAIN_ANIMAL = (9010, 9011, 9012)
OLD_TRAIN_BG = (9210, 9211, 9212)
PUBLIC_SPLIT = {0: 'train', 1: 'train', 2: 'train', 3: 'train', 4: 'train', 5: 'train',
                6: 'train', 7: 'test', 8: 'cal', 9: 'test'}


def bbox_from_mask(mask):
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def mask_to_box(mask):
    return bbox_from_mask(mask.astype(bool))


def load_public(split):
    z = np.load(PUB / 'sprites.npz')
    b = np.load(PUB / 'backgrounds.npz')
    sm = z['split'].astype(str) == split
    bm = b['split'].astype(str) == split
    return ({k: (v[sm] if v.shape[:1] == (len(z['species']),) else v) for k, v in z.items()},
            {k: (v[bm] if v.shape[:1] == (len(b['pov']),) else v) for k, v in b.items()})


def public_sprite_pools():
    z, _ = load_public('train')
    species = z['species'].astype(str)
    cat = z['source_category'].astype(str)
    pools = defaultdict(list)
    other_cats = defaultdict(list)
    for i in range(len(species)):
        box = z['box'][i]
        x1, y1, x2, y2 = map(int, box)
        mask = z['mask'][i].astype(bool)[y1:y2, x1:x2]
        if mask.sum() < 8:
            continue
        item = (z['pov'][i][y1:y2, x1:x2].copy(), mask.copy())
        k = species[i]
        pools[k].append(item)
        if k == 'other':
            other_cats[cat[i]].append(item)
    return dict(pools), dict(other_cats)


def local_train_records():
    """Return raw local object frames by condition and background images."""
    cond = defaultdict(list)
    backgrounds = []
    # Old YOLO 01 training maps: masks only; class from species.
    for seed in OLD_TRAIN_ANIMAL:
        z = np.load(BASE / f'{seed}.npz', allow_pickle=True)
        for im, m, sp, g in zip(z['pov'], z['mask'], z['species'], z['group']):
            g = str(g)
            sp = str(sp)
            if sp == 'empty':
                # old wall/open backgrounds
                backgrounds.append(im.copy())
                continue
            cls = C[sp]
            box = mask_to_box(m)
            c = 'normal' if g in ('near', 'far') else ('hit' if g == 'red_phase'
                                                        else 'moving' if g == 'moving' else 'normal')
            cond[c].append((im.copy(), [(box, cls)]))
    for seed in OLD_TRAIN_BG:
        z = np.load(BASE / 'edges_01' / f'{seed}.npz', allow_pickle=True)
        for im in z['pov']:
            backgrounds.append(im.copy())
    # New maps: all frames with objects; background maps separately.
    for seed in TRAIN_LOCAL:
        z = np.load(LOC / f'{seed}.npz')
        by_frame = defaultdict(list)
        for fi, sp, box in zip(z['object_frame'], z['object_species'], z['object_box']):
            by_frame[int(fi)].append((list(map(int, box)), C[str(sp)]))
        pov = z['pov']
        for fi, g in enumerate(z['frame_group'].astype(str)):
            gc = {'normal_near': 'normal', 'normal_far': 'normal', 'close': 'close',
                  'hit': 'hit', 'black_sheep': 'black', 'black_sheep_hit': 'black',
                  'group_wolf': 'group', 'other': 'other', 'moving': 'moving'}[g]
            cond[gc].append((pov[fi].copy(), by_frame[fi]))
    for seed in TRAIN_BG:
        z = np.load(LOCBG / f'{seed}.npz')
        for im in z['pov']:
            backgrounds.append(im.copy())
    cond['background'] = [(im, []) for im in backgrounds]
    return {k: v for k, v in cond.items()}, backgrounds


def train_backgrounds():
    out = []
    z, b = load_public('train')
    out.extend([im.copy() for im in b['pov']])
    for seed in OLD_TRAIN_ANIMAL:
        z2 = np.load(BASE / f'{seed}.npz', allow_pickle=True)
        for im, sp in zip(z2['pov'], z2['species']):
            if str(sp) == 'empty':
                out.append(im.copy())
    for seed in OLD_TRAIN_BG:
        z2 = np.load(BASE / 'edges_01' / f'{seed}.npz', allow_pickle=True)
        out.extend([im.copy() for im in z2['pov']])
    for seed in TRAIN_BG:
        z2 = np.load(LOCBG / f'{seed}.npz')
        out.extend([im.copy() for im in z2['pov']])
    return out


def local_eval_records(local_seeds, bg_seeds):
    frames = []
    for seed in local_seeds:
        z = np.load(LOC / f'{seed}.npz')
        split = str(z['frame_split'][0])
        by_frame = defaultdict(list)
        for fi, sp, box in zip(z['object_frame'], z['object_species'], z['object_box']):
            by_frame[int(fi)].append((list(map(int, box)), C[str(sp)]))
        pov = z['pov']
        seqs = z['frame_sequence'].astype(str)
        groups = z['frame_group'].astype(str)
        for fi in range(len(pov)):
            frames.append(dict(image=pov[fi].copy(), objects=by_frame[fi], map=str(seed),
                               sequence=str(seqs[fi]), source='local_' + split,
                               group=str(groups[fi]), background=False))
    for seed in bg_seeds:
        z = np.load(LOCBG / f'{seed}.npz')
        split = str(z['frame_split'][0])
        pov = z['pov']
        seqs = z['frame_sequence'].astype(str)
        groups = z['frame_group'].astype(str)
        for fi in range(len(pov)):
            frames.append(dict(image=pov[fi].copy(), objects=[], map=str(seed),
                               sequence=str(seqs[fi]), source='local_' + split,
                               group='hardbg_' + str(groups[fi]), background=True))
    return frames


def paste_one(sprite, mask, bg, rng, training=False):
    """Paste one sprite on bg; return image and xyxy box, or None if it fails."""
    rgb = sprite
    m = mask.astype(bool)
    if m.sum() < 8:
        return None
    size = float(np.exp(rng.uniform(np.log(7), np.log(62))))
    factor = float(np.clip(size / max(m.shape), .12, 3.))
    w, h = [max(4, round(z * factor)) for z in m.shape[::-1]]
    for _ in range(20):
        x = int(rng.integers(1, 128 - w))
        y = int(rng.integers(max(1, 26 - h // 2), min(128 - h, 105 - h // 2)))
        break
    patch = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST)
    mm = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if mm.sum() < 8:
        return None
    im = bg.copy()
    im[y:y + h, x:x + w][mm] = patch[mm]
    yy, xx = np.where(mm)
    return im, [int(x + xx.min()), int(y + yy.min()), int(x + xx.max() + 1), int(y + yy.max() + 1)]


def paste_sprites(items, bg, rng):
    """items: list of (sprite, mask, class). No-overlap placement."""
    im = bg.copy()
    labels = []
    occupied = []
    for rgb, m, k in items:
        size = float(np.exp(rng.uniform(np.log(7), np.log(62))))
        factor = float(np.clip(size / max(m.shape), .12, 3.))
        w, h = [max(4, round(z * factor)) for z in m.shape[::-1]]
        placed = False
        for _ in range(15):
            x = int(rng.integers(1, 128 - w))
            y = int(rng.integers(max(1, 26 - h // 2), min(128 - h, 105 - h // 2)))
            if all(u + 2 < x or a > x + w + 2 or v + 2 < y or b > y + h + 2
                   for a, b, u, v in occupied):
                placed = True
                break
        if not placed:
            continue
        patch = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST)
        mm = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if mm.sum() < 8:
            continue
        im[y:y + h, x:x + w][mm] = patch[mm]
        yy, xx = np.where(mm)
        box = [int(x + xx.min()), int(y + yy.min()), int(x + xx.max() + 1), int(y + yy.max() + 1)]
        labels.append((box, k))
        occupied.append(tuple(box))
    return im, labels


def build_public_eval(split, seed):
    """Held-out public calibration/test set: each sprite once on a split background,
    plus one background-only image per split background."""
    z, b = load_public(split)
    rng = np.random.default_rng(seed)
    images, labels = [], []
    backgrounds = [im.copy() for im in b['pov']]
    for i in range(len(z['species'])):
        x1, y1, x2, y2 = map(int, z['box'][i])
        sprite = z['pov'][i][y1:y2, x1:x2]
        mask = z['mask'][i].astype(bool)[y1:y2, x1:x2]
        res = None
        for _ in range(30):
            bg = backgrounds[int(rng.integers(len(backgrounds)))]
            res = paste_one(sprite, mask, bg, rng)
            if res is not None:
                break
        if res is None:
            raise RuntimeError(f'could not paste public eval sprite {i}')
        im, box = res
        images.append(im)
        labels.append((box, C[str(z['species'][i])]))
    for im in backgrounds:
        images.append(im)
        labels.append(None)
    return images, labels


def cal_eval():
    """Local CAL + held-out public scene 8; object images and background-only frames."""
    frames = local_eval_records(CAL_LOCAL, CAL_BG)
    imgs, labs = build_public_eval('cal', seed=8301)
    frames.extend(public_frames(imgs, labs, 'public:cal', 'public_cal'))
    return frames


def test_eval():
    frames = local_eval_records(TEST_LOCAL, TEST_BG)
    imgs, labs = build_public_eval('test', seed=9301)
    frames.extend(public_frames(imgs, labs, 'public:test', 'public_test'))
    return frames


def build_public_eval_meta(split, seed):
    """Same held-out sprite-on-background images as build_public_eval, plus scene/seq metadata."""
    z, b = load_public(split)
    rng = np.random.default_rng(seed)
    images, labels, metas = [], [], []
    backgrounds = [im.copy() for im in b['pov']]
    for i in range(len(z['species'])):
        x1, y1, x2, y2 = map(int, z['box'][i])
        sprite = z['pov'][i][y1:y2, x1:x2]
        mask = z['mask'][i].astype(bool)[y1:y2, x1:x2]
        res = None
        for _ in range(30):
            bg = backgrounds[int(rng.integers(len(backgrounds)))]
            res = paste_one(sprite, mask, bg, rng)
            if res is not None:
                break
        if res is None:
            raise RuntimeError(f'could not paste public eval sprite {i}')
        im, box = res
        scene = int(z['scene'][i])
        images.append(im)
        labels.append((box, C[str(z['species'][i])]))
        metas.append(dict(scene=scene, obj_index=i, image_id=int(z['image_id'][i]),
                          sequence=f'public:scene{scene}:obj{i:04d}'))
    for i, im in enumerate(backgrounds):
        scene = int(b['scene'][i])
        images.append(im)
        labels.append(None)
        metas.append(dict(scene=scene, obj_index=None, image_id=int(b['image_id'][i]),
                          sequence=f'public:scene{scene}:bg{i:04d}'))
    return images, labels, metas


def test_eval_detailed():
    frames = local_eval_records(TEST_LOCAL, TEST_BG)
    imgs, labs, metas = build_public_eval_meta('test', seed=9301)
    for i, (im, lab, m) in enumerate(zip(imgs, labs, metas)):
        objects = [] if lab is None else [lab]
        frames.append(dict(image=im, objects=objects, map=f"public:scene{m['scene']}",
                           sequence=m['sequence'], source='public_test',
                           group='public_background' if lab is None else 'public_object',
                           background=lab is None, scene=m['scene']))
    return frames


def public_frames(images, labels, map_name, source):
    out = []
    for i, (im, lab) in enumerate(zip(images, labels)):
        objects = [] if lab is None else [lab]
        out.append(dict(image=im, objects=objects, map=map_name,
                        sequence=f'{map_name}:{i:05d}', source=source,
                        group='background' if lab is None else 'public_object',
                        background=lab is None))
    return out


class TrainSampler:
    """Deterministic six-class sampler used identically for A and B."""
    def __init__(self):
        self.raw_by_cond, self.raw_bg = local_train_records()
        self.backgrounds = train_backgrounds()
        self.pools, self.other_cats = public_sprite_pools()
        self.conditions = list(self.raw_by_cond)
        self.class_probs = np.array([.16, .16, .18, .18, .16, .16])
        self.count_probs = [.24, .34, .29, .13]

    def _background(self, rng):
        return self.backgrounds[int(rng.integers(len(self.backgrounds)))]

    def _pick_sprite(self, cls, rng):
        kname = CLASSES[cls]
        if cls == OTHER:
            cats = list(self.other_cats)
            cat = cats[int(rng.integers(len(cats)))]
            pool = self.other_cats[cat]
        else:
            pool = self.pools[kname]
        return pool[int(rng.integers(len(pool)))]

    def sample(self, rng):
        r = rng.random()
        if r < .30:
            # Raw local image, condition-balanced.
            c = self.conditions[int(rng.integers(len(self.conditions)))]
            im, obs = self.raw_by_cond[c][int(rng.integers(len(self.raw_by_cond[c])))]
            im = im.copy()
            labels = list(obs)
            if rng.random() < .5:
                im = im[:, ::-1].copy()
                labels = [([128 - b[2], b[1], 128 - b[0], b[3]], k) for b, k in labels]
            im = cv2.convertScaleAbs(im, alpha=rng.uniform(.72, 1.18), beta=rng.uniform(-4, 5))
            return im, labels
        else:
            bg = self._background(rng)
            if r < .45:
                # forced multi-wolf (15% absolute)
                n = int(rng.integers(2, 5))
                items = [(rgb, m, WOLF) for rgb, m in
                         (self._pick_sprite(WOLF, rng) for _ in range(n))]
            else:
                n = int(rng.choice(4, p=self.count_probs))
                items = []
                for _ in range(n):
                    k = int(rng.choice(6, p=self.class_probs))
                    rgb, m = self._pick_sprite(k, rng)
                    items.append((rgb, m, k))
            im, out = paste_sprites(items, bg, rng)
            if rng.random() < .5:
                im = im[:, ::-1].copy()
                out = [([128 - b[2], b[1], 128 - b[0], b[3]], k) for b, k in out]
            im = cv2.convertScaleAbs(im, alpha=rng.uniform(.72, 1.18), beta=rng.uniform(-4, 5))
            return im, out

    def batch(self, epoch, step, batch=16, seed=20261217):
        rng = np.random.default_rng([seed, epoch, step])
        images, labels = [], []
        for _ in range(batch):
            im, labels_i = self.sample(rng)
            images.append(im)
            labels.append([(int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(k))
                           for b, k in labels_i])
        return np.stack(images), labels


if __name__ == '__main__':
    s = TrainSampler()
    print({k: len(v) for k, v in s.raw_by_cond.items()}, 'rawbg', len(s.raw_bg),
          'backgrounds', len(s.backgrounds), 'pools', {k: len(v) for k, v in s.pools.items()},
          'othercats', len(s.other_cats))
    cal = cal_eval(); test = test_eval()
    print('cal frames', len(cal), 'objects', sum(len(f['objects']) for f in cal),
          'bg', sum(f['background'] for f in cal))
    print('test frames', len(test), 'objects', sum(len(f['objects']) for f in test),
          'bg', sum(f['background'] for f in test))
