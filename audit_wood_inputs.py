"""Offline feature-schema and imitation audit; no training or new holdout tuning."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from benchmark_wood import FROZEN, ROOT, ALLOWED, load_skill_agent, to_tensors, MACROS, write_json
import final_bc_wood.features as features
from final_bc_wood.tasks import TASK_INDEX, TASKS

torch.set_num_threads(1)
out = ROOT / 'diagnostics/wood_input_audit_20261210'
out.mkdir(exist_ok=True)
assert not (out / 'audit.json').exists(), 'Completed audit must not be overwritten'
agent = load_skill_agent(FROZEN / 'weights/best.pt')
metadata = json.loads((ROOT / 'project/AI_homework/524030910030/524030910030/results/final_bc_wood/training.json').read_text())
new_inventory = features.INVENTORY_ITEMS
legacy_inventory = ('log', 'planks', 'stick', 'crafting_table', 'wooden_pickaxe', 'wooden_sword',
                    'dirt', 'cobblestone', 'coal', 'torch', 'furnace', 'beef', 'porkchop',
                    'cooked_beef', 'cooked_porkchop')
assert new_inventory[:len(legacy_inventory)] == legacy_inventory
features.INVENTORY_ITEMS = legacy_inventory
width = features.vector_size()
offset = len(features.VECTOR_NAMES) + 2 + len(legacy_inventory)


def load(paths):
    parts = []
    counts = []
    for path in paths:
        with np.load(path) as f:
            d = {k: f[k].copy() for k in ('vec', 'pov', 'mask', 'labels')}
        tasks = features.task_of_vectors(d['vec'])
        keep = np.isin(tasks, [TASK_INDEX[n] for n in ('wood', 'craft', 'tools')])
        keep &= np.array([MACROS[int(n)] in ALLOWED for n in d['labels']])
        d = {k: v[keep] for k, v in d.items()}
        d['vec'] = np.pad(d['vec'], ((0, 0), (0, max(0, width - d['vec'].shape[1]))))
        d['mask'] = np.pad(d['mask'], ((0, 0), (0, len(MACROS) - d['mask'].shape[1])))
        start = features.core_vector_size() - len(TASKS)
        d['vec'][:, start:start + len(TASKS)] = 0
        d['vec'][:, start + TASK_INDEX['wood']] = 1
        d['mask'] &= np.array([n in ALLOWED for n in MACROS])
        parts.append(d)
        counts.append(dict(path=path, samples=len(d['labels'])))
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}, counts


def evaluate(data, kind):
    rng = np.random.default_rng(309)
    pov = data['pov']
    vec = data['vec']
    if kind == 'v120_shift':
        vec = np.concatenate([vec[:, :offset], np.zeros((len(vec), 6), np.float32), vec[:, offset:]], axis=1)
    if kind == 'shuffled_images':
        pov = pov[rng.permutation(len(pov))]
    if kind == 'zero_images':
        pov = np.zeros_like(pov)
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(vec), 128):
            logits, _ = agent.wood_model(to_tensors(dict(vec=vec[i:i+128], pov=pov[i:i+128], mask=data['mask'][i:i+128]), 'cpu'))
            prob = logits.softmax(-1).numpy()
            probs.append(prob)
            preds.append(prob.argmax(-1))
    pred, prob = np.concatenate(preds), np.concatenate(probs)
    y = data['labels']
    classes = {}
    for c in np.unique(y):
        select = y == c
        classes[MACROS[c]] = dict(support=int(select.sum()), recall=float((pred[select] == c).mean()),
                                 predicted_count=int((pred == c).sum()),
                                 mean_probability_on_true_class=float(prob[select, c].mean()),
                                 confusions={MACROS[int(k)]: int(v) for k, v in Counter(pred[select]).most_common(3)})
    return dict(samples=len(y), accuracy=float((pred == y).mean()),
                macro_recall=float(np.mean([v['recall'] for v in classes.values()])),
                expected_sample_accuracy=float(prob[np.arange(len(y)), y].mean()), classes=classes), pred


def names(inventory):
    return ([n for n, _ in features.VECTOR_NAMES] + ['yaw_sin', 'yaw_cos'] +
            ['inventory:' + n for n in inventory] + ['hand:' + n for n in features.HAND_ITEMS] +
            ['task:' + n.name for n in TASKS] + list(features.EXTRA_NAMES) +
            ['extra_task:%d' % i for i in range(features._task_counts()[1])])


old_names, new_names = names(legacy_inventory), names(new_inventory)
report = dict(model_vec_dim=agent.wood_model.vec_dim, legacy_vector_length=width,
              current_vector_length=len(new_names), insertion_index=offset,
              old_inventory=list(legacy_inventory), current_inventory=list(new_inventory),
              misinterpreted_columns=[dict(index=i, expected=old_names[i], actual=new_names[i])
                                     for i in range(min(agent.wood_model.vec_dim, len(old_names))) if old_names[i] != new_names[i]],
              note='Historical validation is diagnostic, not a new final holdout. v120 shift assumes zero added meat items.')
for split in ('train', 'heldout'):
    data, episodes = load(metadata[split + '_episodes'])
    report[split] = {'episodes': episodes}
    baseline = None
    for kind in ('original_layout', 'v120_shift', 'shuffled_images', 'zero_images'):
        result, pred = evaluate(data, kind)
        if baseline is None:
            baseline = pred
        result['changed_predictions_vs_original'] = float((pred != baseline).mean())
        report[split][kind] = result
        print('WOOD_OFFLINE', split, kind, result['samples'], result['accuracy'], result['macro_recall'], flush=True)
    np.savez_compressed(out / (split + '_diagnostic_data.npz'), **data, pred=baseline)
assert abs(report['heldout']['original_layout']['accuracy'] - metadata['heldout_action_accuracy']) < 1e-9
write_json(out / 'audit.json', report)
print('WOOD_INPUT_AUDIT_COMPLETE', agent.wood_model.vec_dim, width, len(new_names), flush=True)
