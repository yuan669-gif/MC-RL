"""YOLO 03 training/evaluation pools: new controlled water scenes + old YOLO 02 replay."""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))

from yolo02_data import TrainSampler  # noqa: E402
from yolo02_model import CLASSES, NUM_CLASSES  # noqa: E402

NEW = RUN / 'data' / 'new'
SPLITS = ('train', 'cal', 'test')


def load_new_frames(root=NEW):
    frames = []
    for p in sorted(Path(root).glob('*.npz')):
        z = np.load(p)
        by_frame = defaultdict(list)
        for fi, sp, box in zip(z['object_frame'], z['object_species'], z['object_box']):
            by_frame[int(fi)].append((list(map(int, box)), CLASSES.index(str(sp))))
        pov = z['pov']
        for i in range(len(pov)):
            frames.append(dict(image=pov[i].copy(), objects=by_frame[i], map=str(int(z['frame_map'][i])),
                               split=str(z['frame_split'][i]), sequence=str(z['frame_sequence'][i]),
                               group=str(z['frame_group'][i]), source=str(z['frame_source'][i]),
                               tick=int(z['frame_tick'][i]), frame_id=str(z['frame_id'][i]),
                               water_fraction=float(z['frame_water_fraction'][i]), review=str(z['frame_review'][i])))
    return frames


def new_pools(root=NEW):
    out = defaultdict(list)
    for f in load_new_frames(root):
        out[f['group']].append(f)
    return out


def flip_labels(im, labels):
    im = im[:, ::-1].copy()
    labels = [([128 - int(b[2]), int(b[1]), 128 - int(b[0]), int(b[3])], int(k))
              for b, k in labels]
    return im, labels


def aug_new(im, labels, rng):
    if rng.random() < .5:
        im, labels = flip_labels(im, labels)
    if rng.random() < .7:
        im = cv2.convertScaleAbs(im, alpha=float(rng.uniform(.72, 1.18)),
                                 beta=float(rng.uniform(-4, 5)))
    return im, labels


class Yolo03Sampler:
    """Deterministic 16-image batch: 4 water neg, 2 other neg, 4 water prey,
    2 wolf/other, 4 old YOLO 02 training replay with positives.

    The new land-prey pool is retained for evaluation/future runs; it is not
    silently folded into the requested start composition.
    """
    def __init__(self, root=NEW):
        self.new = new_pools(root)
        self.old = TrainSampler()

    def _pick(self, group, rng):
        pool = self.new[group]
        if not pool:
            raise RuntimeError(f'empty new pool {group}')
        f = pool[int(rng.integers(len(pool)))]
        im = f['image'].copy()
        labels = [(list(b), int(k)) for b, k in f['objects']]
        im, labels = aug_new(im, labels, rng)
        return im, [(int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(k)) for b, k in labels]

    def _old_positive(self, rng):
        for _ in range(30):
            im, labels = self.old.sample(rng)
            if labels:
                return im, [(int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(k)) for b, k in labels]
        raise RuntimeError('no old positive sample')

    def batch(self, epoch, step, batch=16, seed=20261218):
        rng = np.random.default_rng([int(seed), int(epoch), int(step)])
        images, labels = [], []
        groups = ['water_empty'] * 4 + ['other_empty'] * 2 + ['water_prey'] * 4 + \
                 ['wolf_other'] * 2
        for g in groups:
            im, lab = self._pick(g, rng)
            images.append(im)
            labels.append(lab)
        for _ in range(4):
            im, lab = self._old_positive(rng)
            images.append(im)
            labels.append(lab)
        while len(images) < batch:
            im, lab = self._old_positive(rng)
            images.append(im)
            labels.append(lab)
        return np.stack(images[:batch]), labels[:batch]

    def composition(self, epoch, step, batch=16, seed=20261218):
        rng = np.random.default_rng([int(seed), int(epoch), int(step)])
        images, labels = self.batch(epoch, step, batch, seed)
        return dict(images=len(images), empty=sum(not l for l in labels),
                    objects=sum(len(l) for l in labels),
                    old_positive=4)
