"""Configuration for the independent wood/mine visual detector module."""
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / 'data' / 'woodvision' / 'v1'
RUN_ROOT = PROJECT_ROOT / 'runs' / 'woodvision'
WEIGHT_ROOT = MODULE_ROOT / 'weights'

IMAGE_SIZE = 128
FOV_DEGREES = 130.0        # Minecraft 1.11.2 options.txt fov:1.5 -> 40*1.5+70
EYE_HEIGHT = 1.62
CLASSES = ('trunk',)
NUM_CLASSES = len(CLASSES)
OBJECT_CLASSES = {
    'trunk': {'min_width': 2, 'min_height': 2},
}

# The plan's suggested, unused seeds.  Do not use the ten course evaluation seeds.
SPLIT_SEEDS = {
    'train': (51001, 51002, 51003, 51004, 51005, 51006, 51007, 51008),
    'cal': (51009, 51010),
    'test': (51011, 51012, 51013),
    'closed_loop': (51014, 51015, 51016, 51017, 51018),
}
SEED_TO_SPLIT = {seed: split for split, seeds in SPLIT_SEEDS.items() for seed in seeds}
COURSE_SEEDS = (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)

# The label grid is wider than the original mc_rl privileged grid, so trees
# visible at the native 128px / 130 degree view are not silently unlabeled.
GRID_MIN = (-24, -4, -24)
GRID_MAX = (24, 14, 24)
GRID_SHAPE = tuple(hi - lo + 1 for lo, hi in zip(GRID_MIN, GRID_MAX))
GRID_CELLS = GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]

TRAIN_DEFAULTS = dict(
    epochs=30,
    steps=60,
    batch=16,
    lr=2e-3,
    weight_decay=5e-4,
    seed=237,
    min_object_score=0.10,
    nms_iou=0.45,
    max_det=20,
    background_fp_max=0.05,
)
