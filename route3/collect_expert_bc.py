"""Collect non-course teacher decision data for the multi-head expert BC.

Records the Opening selector, HomeShaft chooser and HuntLine search chooser while
the full rule teacher plays one map.  It only adds observations/labels; the teacher
and its actions are unchanged.  Run one seed per Windows run_map_test.py wrapper.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from joint_day import run, make_env
from joint_night import torch
import home_shaft
import hunt_line
import open_scan
import student_opening

SHAFT_ACTIONS = (
    'stop_flood', 'surface', 'stop_return_timeout', 'return_home', 'home_brake',
    'equip_pickaxe', 'stop_cave_drop', 'stop_shaft_drift', 'stop_shaft_blocked',
    'shaft_settle', 'shaft_aim', 'shaft_dig', 'stop_level_change', 'shaft_back',
    'mine_brake', 'stop_return_blocked', 'stop_four_arms', 'mine_walk', 'aim', 'chop',
)
HUNT_ACTIONS = ('hunt_out', 'hunt_return', 'hunt_beyond')
SHAFT_INDEX = {name: i for i, name in enumerate(SHAFT_ACTIONS)}
HUNT_INDEX = {name: i for i, name in enumerate(HUNT_ACTIONS)}


def common_state(s, t):
    hand = str(s.get('hand', 'air'))
    return [
        min(t, 24000) / 24000.0,
        float(s.get('life', 20)) / 20.0,
        float(s.get('food', 20)) / 20.0,
        float(s.get('air', 300)) / 300.0,
        float(s.get('y', 64)) / 100.0,
        float(s.get('pitch', 0)) / 90.0,
        float(s.get('yaw', 0)) / 360.0,
        float(s.get('x', 0)) / 400.0,
        float(s.get('z', 0)) / 400.0,
        min(float(s.get('log', 0)), 4) / 4.0,
        float(s.get('planks', 0)) / 8.0,
        float(s.get('stick', 0)) / 8.0,
        float(s.get('crafting_table', 0)),
        float(s.get('wooden_sword', 0)),
        float(s.get('wooden_pickaxe', 0)),
        min(float(s.get('meat', 0)), 4) / 4.0,
        min(float(s.get('coal', 0)), 4) / 4.0,
        min(float(s.get('torch', 0)), 4) / 4.0,
        float(s.get('sky', 0)),
        float(hand == 'wooden_pickaxe'),
        float(hand == 'wooden_sword'),
        float(s.get('light', 0)) / 16.0,
    ]


def shaft_features(q, t, s):
    d = common_state(s, t)
    mode = getattr(q, 'mode', 'return')
    modes = ('return', 'shaft', 'head', 'feet', 'move', 'back')
    d += [float(mode == m) for m in modes]
    home = getattr(q, 'home', (0., 0.))
    d += [
        min(1., sum(abs(x) for x in (s.get('x', 0) - home[0], s.get('z', 0) - home[1])) / 64.0),
        min(1., abs(s.get('y', 64) - getattr(q, 'base', s.get('y', 64))) / 12.0),
        min(1., getattr(q, 'arm', 0) / 4.0),
        min(1., getattr(q, 'step', 0) / 3.0),
        min(1., getattr(q, 'age', 0) / 32.0),
        min(1., getattr(q, 'stable', 0) / 3.0),
        min(1., getattr(q, 'tries', 0) / 21.0),
        min(1., getattr(q, 'retry', 0) / 3.0),
        min(1., getattr(q, 'detour', 0) / 19.0),
        min(1., getattr(q, 'depth', 0) / 12.0),
    ]
    return np.asarray(d, dtype=np.float32)


def hunt_features(line, t, s, i):
    d = common_state(s, t)
    origin = getattr(line, 'origin', (s.get('x', 0), s.get('y', 64), s.get('z', 0)))
    dx, dz = origin[0] - s.get('x', 0), origin[2] - s.get('z', 0)
    ret = getattr(line, 'return_tick', None)
    arr = getattr(line, 'arrival', None)
    start = getattr(line, 'start', t)
    d += [
        min(1., (dx * dx + dz * dz) ** .5 / 32.0),
        min(1., (t - start) / 5000.0),
        float(ret is not None),
        min(1., ((t - ret) if ret is not None else 0) / 2000.0),
        float(arr is not None),
        min(1., getattr(line, 'detours', 0) / 8.0),
        float(getattr(line, 'offset', 0)) / 90.0,
        float(i) / 3.0,
    ]
    return np.asarray(d, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--ticks', type=int, default=24000)
    args = ap.parse_args()
    if args.seed in (11, 23, 47, 83, 149, 211, 307, 401, 503, 607):
        raise SystemExit('course seeds are not training data')
    out = HERE / args.batch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    opening = []
    shaft = []
    hunt = []

    class RecordShaft(home_shaft.Shaft):
        def choose(self, t, s):
            v = shaft_features(self, t, s)
            name, keys = super().choose(t, s)
            shaft.append((t, v, SHAFT_INDEX[name]))
            return name, keys

    class RecordHunt(hunt_line.HuntLine):
        def search(self, t, s, row, i):
            v = hunt_features(self, t, s, i)
            name, keys = super().search(t, s, row, i)
            hunt.append((t, v, HUNT_INDEX[name]))
            return name, keys

    home_shaft.Shaft = RecordShaft
    hunt_line.HuntLine = RecordHunt

    base = open_scan.controller()
    Day = student_opening.wrap(base, opening, None)

    class Game(Day):
        def summary(self, t, s):
            return dict(super().summary(t, s), policy='expert_bc_collect',
                        batch=args.batch, seed=args.seed)

    run(args.seed, Game, out, make_env)

    d = out / str(args.seed)
    data = {}
    if opening:
        ticks, vec, mask, labels, actions = map(np.asarray, zip(*opening))
        data.update(opening_ticks=ticks, opening_vec=np.asarray(vec, np.float32),
                    opening_mask=np.asarray(mask, bool), opening_labels=np.asarray(labels, np.int64),
                    opening_actions=np.asarray(actions, np.int64),
                    opening_names=np.asarray(student_opening.ACTIONS))
    if shaft:
        ticks, vec, labels = map(np.asarray, zip(*shaft))
        data.update(shaft_ticks=ticks, shaft_vec=np.asarray(vec, np.float32),
                    shaft_labels=np.asarray(labels, np.int64),
                    shaft_names=np.asarray(SHAFT_ACTIONS))
    if hunt:
        ticks, vec, labels = map(np.asarray, zip(*hunt))
        data.update(hunt_ticks=ticks, hunt_vec=np.asarray(vec, np.float32),
                    hunt_labels=np.asarray(labels, np.int64),
                    hunt_names=np.asarray(HUNT_ACTIONS))
    np.savez_compressed(d / 'expert_data.npz', **data)
    summary = dict(seed=args.seed, batch=args.batch,
                   opening=len(opening), shaft=len(shaft), hunt=len(hunt),
                   data=str(d / 'expert_data.npz'))
    (d / 'expert_collection.json').write_text(json.dumps(summary, indent=2))
    print('EXPERT_COLLECTED', summary, flush=True)


if __name__ == '__main__':
    main()
