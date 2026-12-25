"""Train a shared-trunk multi-head BC from route3 teacher data.

Opening uses the existing teacher18/teacher18b opening labels. HomeShaft and
HuntLine use the new full-day teacher collections (one train map and one
held-out map by default).  Course seeds are never read.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from student_opening import ACTIONS as OPENING_ACTIONS, FEATURES
from expert_bc_model import ExpertBC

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
OPEN_TRAIN = (78101, 78102, 78103, 78104, 78107, 78108, 78109, 78110)
OPEN_VAL = (78105, 78106, 78111, 78112)
COURSE = {11, 23, 47, 83, 149, 211, 307, 401, 503, 607}


def read(path):
    return json.loads(Path(path).read_text())


def opening_data():
    out = {}
    for folder in ('teacher18', 'teacher18b'):
        for path in sorted((HERE / folder).glob('*/teacher.npz')):
            seed = int(path.parent.name)
            if seed in COURSE:
                raise RuntimeError(f'course seed in teacher data: {seed}')
            z = np.load(path, allow_pickle=False)
            assert tuple(z['feature_names']) == FEATURES
            assert tuple(z['action_names']) == OPENING_ACTIONS
            split = 'train' if seed in OPEN_TRAIN else 'val'
            if seed not in OPEN_VAL:
                assert split == 'train'
            out.setdefault(split, []).append((z['vec'], z['mask'], z['labels']))
    train = [np.concatenate([x[i] for x in out['train']]) for i in range(3)]
    val = [np.concatenate([x[i] for x in out['val']]) for i in range(3)]
    return train, val


def opening_from_maps(data_dir, train_seeds, val_seeds):
    """Use the same 24-map split for Opening as for Shaft/Hunt (no teacher split leak)."""
    base = HERE / data_dir
    parts = {}
    for split, seeds in (('train', train_seeds), ('val', val_seeds)):
        data = []
        for seed in seeds:
            p = base / f'{seed}.npz'
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                if 'opening_vec' not in z.files:
                    continue
                names = tuple(str(x) for x in z['opening_names'])
                if names != tuple(OPENING_ACTIONS):
                    raise RuntimeError(f'opening action names differ in {p}: {names}')
                data.append((z['opening_vec'], z['opening_mask'].astype(bool), z['opening_labels']))
        if not data:
            raise SystemExit(f'no opening data for {split}')
        parts[split] = [np.concatenate([d[i] for d in data]) for i in range(3)]
    return parts['train'], parts['val']


def parse_maps(text):
    return [int(x) for x in str(text).replace(' ', ',').split(',') if x]


def new_head(batch, key, train_seeds, val_seeds, data_dir=None):
    base = HERE / batch
    if data_dir is not None:
        base = HERE / data_dir
    if not base.exists():
        return None
    train_data, val_data = [], []
    for seeds, dest in ((train_seeds, train_data), (val_seeds, val_data)):
        for seed in seeds:
            p = (base / f'{seed}.npz') if data_dir is not None else (base / str(seed) / 'expert_data.npz')
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                if f'{key}_vec' not in z:
                    continue
                dest.append((z[f'{key}_vec'], z[f'{key}_labels']))
    if not train_data:
        return None
    x = np.concatenate([a for a, _ in train_data])
    y = np.concatenate([b for _, b in train_data])
    if not val_data:
        return x, y, None, None
    xv = np.concatenate([a for a, _ in val_data])
    yv = np.concatenate([b for _, b in val_data])
    return x, y, xv, yv


def class_weight(y, n):
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n).astype(np.float64)
    w = np.ones(n, dtype=np.float32)
    nz = counts > 0
    w[nz] = (len(y) / (nz.sum() * counts[nz])) ** .5
    return w


def evaluate(model, expert, x, y, mask, batch=512):
    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            v = torch.as_tensor(x[i:i + batch], dtype=torch.float32)
            m = torch.as_tensor(mask[i:i + batch], dtype=torch.bool)
            logits = model(expert, v)
            logits = logits.masked_fill(~m, torch.finfo(logits.dtype).min)
            pred.append(logits.argmax(1).numpy())
    pred = np.concatenate(pred)
    acc = float((pred == y).mean())
    recalls = []
    for c in range(model.actions[expert]):
        ix = y == c
        if ix.any():
            recalls.append(float((pred[ix] == c).mean()))
    return dict(n=int(len(y)), accuracy=acc, macro_recall=float(np.mean(recalls)) if recalls else 0.0,
                per_class={str(c): int((y == c).sum()) for c in range(model.actions[expert])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', default='expert_bc07')
    ap.add_argument('--data-dir', default=None,
                    help='optional directory containing <seed>.npz compact expert features')
    ap.add_argument('--train-maps', default='78101')
    ap.add_argument('--val-maps', default='78111')
    ap.add_argument('--opening-from-data', action='store_true',
                    help='load Opening from the same data-dir/maps instead of teacher18')
    ap.add_argument('--out', default='expert_bc_runs')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    train_maps, val_maps = parse_maps(args.train_maps), parse_maps(args.val_maps)
    if set(train_maps) & set(val_maps):
        raise SystemExit('train/val maps overlap')
    if set(train_maps + val_maps) & COURSE:
        raise SystemExit('course maps are diagnostic-only, not training maps')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)

    if args.opening_from_data:
        if not args.data_dir:
            raise SystemExit('--opening-from-data requires --data-dir')
        (otr, omask, oy), (ova, omaskv, oyv) = opening_from_maps(args.data_dir, train_maps, val_maps)
    else:
        (otr, omask, oy), (ova, omaskv, oyv) = opening_data()
    datasets = {'opening': dict(x=otr, y=oy, mask=omask, xv=ova, yv=oyv, maskv=omaskv,
                                names=OPENING_ACTIONS)}
    for key, names in (('shaft', SHAFT_ACTIONS), ('hunt', HUNT_ACTIONS)):
        got = new_head(args.batch, key, train_maps, val_maps, data_dir=args.data_dir)
        if got is None:
            print('SKIP_HEAD', key, 'no collected data', flush=True)
            continue
        x, y, xv, yv = got
        datasets[key] = dict(
            x=x, y=y, mask=np.ones((len(y), len(names)), dtype=bool),
            xv=xv, yv=yv,
            maskv=np.ones((len(yv), len(names)), dtype=bool) if yv is not None else None,
            names=names)
    if not datasets:
        raise SystemExit('no datasets')
    keys = list(datasets)
    for k in keys:
        d = datasets[k]
        d['mean'] = d['x'].mean(0)
        d['std'] = d['x'].std(0) + 1e-6
    dims = [len(datasets[k]['x'].shape) and datasets[k]['x'].shape[1] for k in keys]
    actions = [len(datasets[k]['names']) for k in keys]
    model = ExpertBC(dims, actions, hidden=args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = {}
    for k in keys:
        d = datasets[k]
        w = class_weight(d['y'], len(d['names']))
        losses[k] = nn.CrossEntropyLoss(weight=torch.tensor(w))
    best = None
    best_state = None
    epochs = args.epochs
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx, k in enumerate(keys):
            d = datasets[k]
            x = torch.as_tensor((d['x'] - d['mean']) / d['std'], dtype=torch.float32)
            y = torch.as_tensor(d['y'], dtype=torch.long)
            m = torch.as_tensor(d['mask'], dtype=torch.bool)
            perm = torch.randperm(len(x))
            for start in range(0, len(x), 128):
                ix = perm[start:start + 128]
                logits = model(idx, x[ix])
                logits = logits.masked_fill(~m[ix], torch.finfo(logits.dtype).min)
                loss = losses[k](logits, y[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss) * len(ix)
        row = dict(epoch=epoch + 1, loss=total / sum(len(datasets[k]['x']) for k in keys))
        for idx, k in enumerate(keys):
            d = datasets[k]
            if d['xv'] is not None:
                row[k] = evaluate(model, idx, (d['xv'] - d['mean']) / d['std'], d['yv'], d['maskv'])
        history.append(row)
        if epoch % 5 == 0 or epoch == epochs - 1:
            print('EPOCH', epoch + 1, {k: round(v['accuracy'], 3) for k, v in row.items()
                                      if isinstance(v, dict)}, flush=True)
        # Choose by mean held-out accuracy across experts with validation data.
        vals = [v['accuracy'] for k, v in row.items() if isinstance(v, dict)]
        score = float(np.mean(vals)) if vals else 0.0
        if best is None or score > best[0]:
            best = (score, epoch + 1, {k: v for k, v in row.items() if isinstance(v, dict)})
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    stem = f'bc_{args.batch}_e{args.epochs}_h{args.hidden}_s{args.seed}'
    torch.save(dict(config=model.config(),
                    state_dict=best_state if best_state is not None else model.state_dict(),
                    dims=dims, actions=actions, keys=keys,
                    names={k: list(datasets[k]['names']) for k in keys},
                    mean={k: datasets[k]['mean'].tolist() for k in keys},
                    std={k: datasets[k]['std'].tolist() for k in keys},
                    epochs=epochs, seed=args.seed, best=best), out / f'{stem}.pt')
    final = {}
    for idx, k in enumerate(keys):
        d = datasets[k]
        if d['xv'] is not None:
            final[k] = evaluate(model, idx, (d['xv'] - d['mean']) / d['std'], d['yv'], d['maskv'])
    report = dict(batch=args.batch, epochs=epochs, hidden=args.hidden, seed=args.seed,
                  keys=keys, dims=dims, actions=actions, best=best, final=final,
                  history=history)
    (out / f'{stem}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=2))
    print('SAVED', out / f'{stem}.pt', flush=True)


if __name__ == '__main__':
    main()
