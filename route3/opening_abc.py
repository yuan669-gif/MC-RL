"""Independent Opening A/B/C comparison on the fixed 16/8 map split.

A: original 22 features (previous teacher action is present)
B: same 22 features, columns 17:20 set to zero (no previous action)
C: event19 five-feature projection with causal Context('memory')

All three use the same 22-dim input slot, 30 fixed epochs, balanced class
sampling, seed 0/1/2, and no held-out checkpoint selection.  This is an
offline fixed-trajectory / feedback simulation, not environment performance.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from learn_opening18 import ACTIONS, FEATURES, fit_bc, Acting
from context_bc18 import Context
from event19 import project

DATA = HERE / 'expert_data'
OUT = HERE / 'opening_abc'
MODELS = OUT / 'models'
PREDICTIONS = OUT / 'predictions'
PREV = list(range(17, 20))
EXPLORE = ACTIONS.index('explore')


def load_maps(seeds):
    parts = []
    for seed in seeds:
        with np.load(DATA / f'{seed}.npz', allow_pickle=False) as z:
            parts.append({
                'seed': int(seed),
                'vec': z['opening_vec'].copy(),
                'mask': z['opening_mask'].copy(),
                'labels': z['opening_labels'].copy(),
                'ticks': z['opening_ticks'].copy(),
                'actions': z['opening_actions'].copy(),
            })
    return parts


def prepare(variant, parts):
    out = []
    for part in parts:
        p = dict(part)
        x = p['vec'].copy()
        if variant == 'B':
            x[:, PREV] = 0.0
        elif variant == 'C':
            ctx = Context('memory')
            x = np.stack([project(ctx(row.copy())) for row in x])
        p['vec'] = x
        out.append(p)
    return out


def stack(parts):
    out = {k: np.concatenate([p[k] for p in parts])
           for k in ('vec', 'mask', 'labels', 'actions')}
    out['groups'] = np.concatenate([np.full(len(p['labels']), p['seed']) for p in parts])
    return out


def json_ready(a):
    return np.asarray(a).tolist()


def evaluate(model, parts, variant, seed):
    act = Acting(model)
    result = {'seed': seed, 'variant': variant, 'maps': {}, 'totals': {}}
    total = {'n': 0, 'teacher_errors': 0, 'feedback_errors': 0,
             'teacher_explore_tp': 0, 'teacher_explore_support': 0,
             'feedback_explore_tp': 0, 'feedback_explore_support': 0}
    for part in parts:
        x, y, t = part['vec'], part['labels'], part['ticks']
        teacher_pred = np.array([act(v, m) for v, m in zip(x, part['mask'])])
        if variant == 'A':
            # Feedback: the first row uses the teacher previous choice; every
            # later row uses the student's own previous prediction (recursive).
            feedback = teacher_pred.copy()
            for i in range(1, len(feedback)):
                row = x[i].copy()
                row[PREV] = 0.0
                row[17 + int(feedback[i - 1])] = 1.0
                feedback[i] = act(row, part['mask'][i])
        elif variant == 'B':
            # No previous action is present, so feedback equals the static run.
            feedback = teacher_pred.copy()
        else:
            # C context is observation-driven; it has no previous-choice slot.
            feedback = teacher_pred.copy()
        t_sel = y == EXPLORE
        f_sel = feedback == EXPLORE
        switch_t = np.flatnonzero(np.r_[True, teacher_pred[1:] != teacher_pred[:-1]])
        switch_f = np.flatnonzero(np.r_[True, feedback[1:] != feedback[:-1]])
        result['maps'][str(part['seed'])] = {
            'n': int(len(y)),
            'ticks': json_ready(t),
            'labels': json_ready(y),
            'teacher_predictions': json_ready(teacher_pred),
            'feedback_predictions': json_ready(feedback),
            'switches_teacher': [[int(t[i]), ACTIONS[int(teacher_pred[i])]] for i in switch_t],
            'switches_feedback': [[int(t[i]), ACTIONS[int(feedback[i])]] for i in switch_f],
            'first_explore_teacher_tick': (int(t[np.flatnonzero(teacher_pred == EXPLORE)[0]])
                                            if (teacher_pred == EXPLORE).any() else None),
            'first_explore_feedback_tick': (int(t[np.flatnonzero(feedback == EXPLORE)[0]])
                                             if (feedback == EXPLORE).any() else None),
            'teacher_explore_tp': int((teacher_pred[t_sel] == EXPLORE).sum()),
            'feedback_explore_tp': int((feedback[t_sel] == EXPLORE).sum()),
            'explore_support': int(t_sel.sum()),
        }
        total['n'] += len(y)
        total['teacher_errors'] += int((teacher_pred != y).sum())
        total['feedback_errors'] += int((feedback != y).sum())
        total['teacher_explore_tp'] += int((teacher_pred[t_sel] == EXPLORE).sum())
        total['teacher_explore_support'] += int(t_sel.sum())
        total['feedback_explore_tp'] += int((feedback[t_sel] == EXPLORE).sum())
        total['feedback_explore_support'] += int(t_sel.sum())
    result['totals'] = total
    return result


def main():
    torch.set_num_threads(1)
    split = json.loads((DATA / 'split.json').read_text())
    train_parts = load_maps(split['train'])
    val_parts = load_maps(split['val'])
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    PREDICTIONS.mkdir(exist_ok=True)
    summary = {'scope': 'offline fixed trajectory; single Opening head; 30 epochs; balanced; seeds 0,1,2',
               'features': list(FEATURES), 'variants': {
                   'A': 'original 22 features, previous action present',
                   'B': 'columns 17:20 zeroed (no previous action)',
                   'C': 'event19 five-feature projection with Context(memory)'},
               'split': split, 'runs': []}
    for variant in ('A', 'B', 'C'):
        tr = stack(prepare(variant, train_parts))
        va = stack(prepare(variant, val_parts))
        for seed in (0, 1, 2):
            print('BEGIN', variant, seed, flush=True)
            model, matrix = fit_bc(tr, va, 30, seed=seed, balanced=True)
            path = MODELS / f'{variant}_seed{seed}.pt'
            torch.save({'state_dict': model.state_dict(), 'variant': variant,
                        'seed': seed, 'features': list(FEATURES), 'epochs': 30}, path)
            report = evaluate(model, prepare(variant, val_parts), variant, seed)
            report['confusion'] = matrix.tolist()
            summary['runs'].append(report)
            (PREDICTIONS / f'{variant}_seed{seed}.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2))
            t = report['totals']
            print('RESULT', variant, seed, 'n', t['n'],
                  'teacher_err', t['teacher_errors'], 'feedback_err', t['feedback_errors'],
                  'teacher_explore', t['teacher_explore_tp'], '/', t['teacher_explore_support'],
                  'feedback_explore', t['feedback_explore_tp'], '/', t['feedback_explore_support'],
                  flush=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print('DONE', OUT / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
