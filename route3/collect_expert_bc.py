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
sys.path.insert(0, str(ROOT / 'experiments' / 'hunt_20261214'))
sys.path.insert(0, str(HERE))

from joint_day import run, make_env
from joint_night import torch
import home_shaft
import hunt_line
import open_scan
import student_opening

SHAFT_ACTIONS = (
    'surface', 'stop_flood', 'soil_look', 'soil_land', 'empty_hand', 'punch_soil',
    'return_clear', 'return_home', 'stop_center_blocked', 'home_brake',
    'center_shaft', 'stop_cave_drop', 'stop_shaft_drift', 'stop_shaft_blocked',
    'shaft_settle', 'shaft_aim', 'equip_pickaxe', 'shaft_dig', 'stop_level_change',
    'stop_return_blocked', 'shaft_back', 'mine_brake', 'stop_four_arms',
    'mine_walk', 'aim', 'chop', 'stop_branch_blocked', 'stop_drift',
    'stop_layer_timeout', 'stop_no_seam', 'stop_retreat', 'turn_mine', 'stop_blocked',
)
HUNT_ACTIONS = ('search', 'pursue')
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


def shaft_features(q, t, s, frame=None):
    d = common_state(s, t)
    mode = getattr(q, 'mode', 'return')
    modes = ('return', 'shaft', 'head', 'feet', 'move', 'back',
             'seam', 'branch_return', 'retreat')
    d += [float(mode == m) for m in modes]
    home = getattr(q, 'home', (0., 0.))
    base = getattr(q, 'base', None)
    if base is None:
        base = s.get('y', 64)
    center = getattr(q, 'center', None)
    if center is None:
        center = home
    d += [
        min(1., sum(abs(x) for x in (s.get('x', 0) - home[0], s.get('z', 0) - home[1])) / 64.0),
        min(1., sum(abs(x) for x in (s.get('x', 0) - center[0], s.get('z', 0) - center[1])) / 8.0),
        min(1., abs(s.get('y', 64) - base) / 12.0),
        min(1., getattr(q, 'arm', 0) / 4.0),
        float(getattr(q, 'side', 0)),
        min(1., getattr(q, 'step', 0) / 3.0),
        min(1., getattr(q, 'age', 0) / 160.0),
        min(1., getattr(q, 'stable', 0) / 3.0),
        min(1., getattr(q, 'tries', 0) / 21.0),
        min(1., getattr(q, 'retry', 0) / 3.0),
        min(1., getattr(q, 'detour', 0) / 19.0),
        min(1., getattr(q, 'depth', 0) / 12.0),
        min(1., getattr(q, 'swings', 0) / 40.0),
        min(1., getattr(q, 'failures', 0) / 4.0),
        min(1., getattr(q, 'still', 0) / 3.0),
        min(1., getattr(q, 'branch_steps', 0) / 8.0),
        float(getattr(q, 'pick', False)),
        min(1., (t - getattr(q, 'layer_tick', t)) / 180.0),
        min(1., (t - getattr(q, 'since', t)) / 150.0),
    ]
    if frame is not None:
        patch = np.asarray(frame[52:76, 52:76], dtype=np.float32) / 255.0
        outside = np.asarray(frame[54:74, 54:74], dtype=np.float32) / 255.0
        d += [float(patch.mean()), float(patch.std()), float(outside.mean()), float(outside.std()),
              float(outside[:, :, 1].mean()), float(outside[:, :, 1].std())]
    else:
        d += [0.0] * 6
    return np.asarray(d, dtype=np.float32)


def hunt_features(line, t, s, detail):
    d = common_state(s, t)
    origin = getattr(line, 'origin', (s.get('x', 0), s.get('y', 64), s.get('z', 0)))
    dx, dz = origin[0] - s.get('x', 0), origin[2] - s.get('z', 0)
    start = getattr(line, 'start', t)
    target = detail.get('target') or {}
    d += [
        float(getattr(line, 'mode', 'search') == 'pursue'),
        min(1., (dx * dx + dz * dz) ** .5 / 32.0),
        min(1., (t - start) / 5000.0),
        min(1., getattr(line, 'lost_checks', 0) / 6.0),
        min(1., getattr(line, 'detours', 0) / 8.0),
        float(getattr(line, 'target', None) is not None),
        float(bool(target)),
        min(1., float(target.get('range_estimate') or 0) / 16.0)
        if target.get('range_estimate') is not None else 0.0,
        float(detail.get('pack_risk', False)),
        float(detail.get('wolf_conflict', False)),
    ]
    return np.asarray(d, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--ticks', type=int, default=24000)
    args, unknown = ap.parse_known_args()
    if unknown:
        print('COLLECT_IGNORED_ARGS', unknown, flush=True)
    if args.seed in (11, 23, 47, 83, 149, 211, 307, 401, 503, 607):
        raise SystemExit('course seeds are not training data')
    out = HERE / args.batch
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    opening = []
    shaft = []
    hunt = []

    def recording_shaft(shaft_cls):
        class RecordShaft(shaft_cls):
            def choose(self, t, s, frame=None):
                v = shaft_features(self, t, s, frame)
                name, keys = super().choose(t, s, frame)
                shaft.append((t, v, SHAFT_INDEX[name]))
                return name, keys
        return RecordShaft

    class RecordHunt(hunt_line.HuntLine):
        def observe(self, t, s, detail, agent):
            # Record only information visible before the teacher transition.
            # The old version called super() first, which put the post-transition
            # mode / target-presence into features and leaked the label.
            visible = hunt_features(self, t, s, detail)
            super().observe(t, s, detail, agent)
            hunt.append((t, visible, HUNT_INDEX[getattr(self, 'mode', 'search')]))

    original_with_shaft = home_shaft.with_shaft

    def with_recorded_shaft(base, *args, **kwargs):
        # open_scan may pass LocalShaft positionally; keep its exact decision code
        # and only add a recording subclass.
        if args:
            shaft_cls = args[0]
        else:
            shaft_cls = kwargs.pop('shaft_type', home_shaft.Shaft)
        return original_with_shaft(base, shaft_type=recording_shaft(shaft_cls), **kwargs)

    home_shaft.Shaft = recording_shaft(home_shaft.Shaft)
    home_shaft.with_shaft = with_recorded_shaft
    hunt_line.HuntLine = RecordHunt

    base = open_scan.controller()
    Day = student_opening.wrap(base, opening, None)

    class Game(Day):
        def advance(self, t, s, placed):
            phase = super().advance(t, s, placed)
            # The decision heads are exercised before the shelter half; stop the
            # data-collection episode at the requested horizon to save CPU.
            if t >= args.ticks:
                return 'end'
            return phase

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
