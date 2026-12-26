"""Prototype Manager phase BC from existing teacher traces only.

This is a phase-transition predictor, not an executable option-level DAPG
manager.  It uses the recorded state before the action and the previous
observed phase; it never uses the same-tick phase, macro, detail or future
milestones as input.  The phase in each trace row is a weak label produced
after the teacher advance/act, so transition metrics are diagnostic.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'manager_bc_proto'
SPLIT = json.loads((HERE / 'expert_data' / 'split.json').read_text())
COVERAGE = json.loads((ROOT / 'AI_SHARED' / 'REPORTS' / 'GPT_MANAGER_COVERAGE.json').read_text())
PHASES = ('explore', 'wood', 'craft', 'tools', 'hunt', 'mine', 'night')
STATE = ('life', 'food', 'air', 'x', 'y', 'z', 'yaw', 'pitch', 'log', 'dirt',
         'cobblestone', 'sky', 'dy', 'planks', 'stick', 'crafting_table',
         'wooden_sword', 'wooden_pickaxe', 'meat', 'coal', 'torch', 'light', 'sun')


def load_rows(split):
    rows = []
    source = {m['seed']: m['source'] for m in COVERAGE['maps']}
    for seed in split:
        folder = ROOT / source[seed].replace('\\', '/')
        prev = None
        with (folder / 'trace.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                r = json.loads(line)
                phase = r.get('phase')
                if phase not in PHASES:
                    prev = phase
                    continue
                state = r['state']
                features = [float(state.get(k, 0.0)) for k in STATE]
                features.append(float(r['tick']) / 24000.0)
                features.extend(1.0 if prev == p else 0.0 for p in PHASES)
                rows.append((seed, int(r['tick']), np.asarray(features, np.float32),
                             PHASES.index(phase), None if prev not in PHASES else PHASES.index(prev)))
                prev = phase
    return rows


class Net(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, len(PHASES)),
        )

    def forward(self, x):
        return self.net(x)


def fit(train, val, seed, use_prev=True):
    torch.manual_seed(seed)
    xs = torch.tensor(np.stack([r[2] for r in train]))
    ys = torch.tensor([r[3] for r in train], dtype=torch.long)
    if not use_prev:
        xs[:, -len(PHASES):] = 0.0
    mean = xs.mean(0)
    std = xs.std(0).clamp_min(1e-4)
    xs = (xs - mean) / std
    xv = torch.tensor(np.stack([r[2] for r in val]))
    yv = np.asarray([r[3] for r in val])
    if not use_prev:
        xv[:, -len(PHASES):] = 0.0
    xv = (xv - mean) / std
    net = Net(xs.shape[1])
    counts = np.bincount(ys.numpy(), minlength=len(PHASES))
    weights = torch.tensor(np.where(counts > 0, counts.sum() / (len(PHASES) * counts), 0.0),
                           dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    rng = np.random.RandomState(seed)
    for epoch in range(30):
        perm = rng.permutation(len(xs))
        net.train()
        for start in range(0, len(perm), 128):
            ix = perm[start:start + 128]
            opt.zero_grad()
            loss = loss_fn(net(xs[ix]), ys[ix])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(xv).argmax(1).numpy()
    return pred, yv, counts, mean, std


def metrics(pred, y, rows):
    confusion = np.zeros((len(PHASES), len(PHASES)), np.int64)
    for p, t in zip(pred, y):
        confusion[t, p] += 1
    support = confusion.sum(1)
    recall = [float(confusion[i, i] / support[i]) if support[i] else None
              for i in range(len(PHASES))]
    transitions = np.asarray([r[4] is not None and r[4] != r[3] for r in rows])
    tpred = pred[transitions]
    ty = y[transitions]
    tconf = np.zeros((len(PHASES), len(PHASES)), np.int64)
    for p, t in zip(tpred, ty):
        tconf[t, p] += 1
    tsupport = tconf.sum(1)
    trecall = [float(tconf[i, i] / tsupport[i]) if tsupport[i] else None
               for i in range(len(PHASES))]
    return {
        'accuracy': float((pred == y).mean()),
        'macro_recall': float(np.mean([r for r in recall if r is not None])),
        'support': support.tolist(),
        'recall': recall,
        'transition_rows': int(transitions.sum()),
        'transition_accuracy': float((tpred == ty).mean()) if len(ty) else None,
        'transition_macro_recall': float(np.mean([r for r in trecall if r is not None]))
        if any(r is not None for r in trecall) else None,
        'transition_support': tsupport.tolist(),
        'transition_recall': trecall,
        'confusion': confusion.tolist(),
        'transition_confusion': tconf.tolist(),
    }


def main():
    torch.set_num_threads(1)
    train_rows = load_rows(SPLIT['train'])
    val_rows = load_rows(SPLIT['val'])
    results = {'scope': 'sparse teacher traces; phase is weak label after action; '
                        'input state before action and optional previous phase; not DAPG; '
                        'with_prev vs no_prev ablation',
               'features': list(STATE) + ['tick/24000'] + ['prev_' + p for p in PHASES],
               'names': list(PHASES), 'split': SPLIT, 'runs': []}
    for use_prev in (True, False):
        for seed in (0, 1, 2):
            pred, y, counts, mean, std = fit(train_rows, val_rows, seed, use_prev)
            m = metrics(pred, y, val_rows)
            m['seed'] = seed
            m['variant'] = 'with_prev_phase' if use_prev else 'no_prev_phase'
            m['train_counts'] = counts.tolist()
            results['runs'].append(m)
            print('MANAGER_BC', m['variant'], seed, m['accuracy'], m['macro_recall'],
                  m['transition_accuracy'], m['transition_macro_recall'], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (ROOT / 'AI_SHARED' / 'REPORTS' / 'MANAGER_BC_PROTOTYPE.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
