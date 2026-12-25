"""One RGB training run with separate center-material and conditional reach labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from spatial_wood_model import SpatialWoodModel
from wood_sensor_schema import spatial_targets, targets_from_record


ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / 'diagnostics/wood_pairs_anchored_20261211'
LEGACY = {
    'wood_crosshair_data_20261210': tuple(range(33410, 33418)),
    'wood_crosshair_guided_20261210': tuple(range(33420, 33428)),
}
VALIDATION_MAPS = {33416, 33417, 33425, 33426, 33427}
PAIR_MAPS = {33401, 33424, 33425}
HEADS = ('center_log', 'log_reachable')
THRESHOLD = 0.5


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(path)


def load_records(boundary=None):
    records = []

    def add(seed, source, row, image, labels):
        frame_hash = hashlib.sha256(image.tobytes()).hexdigest()
        assert image.shape == (64, 64, 3) and image.dtype == np.uint8
        assert frame_hash == row['frame_sha256'], (seed, row['row'])
        assert labels['log_reachable'] < 0 or labels['center_log'] == 1
        records.append((seed, source, row['row'], frame_hash, image, labels))

    for source, seeds in LEGACY.items():
        cohort = ROOT / 'diagnostics' / source
        assert (cohort / 'complete.json').exists()
        for seed in seeds:
            folder = cohort / str(seed)
            rows = [json.loads(line) for line in (folder / 'records.jsonl').read_text().splitlines()]
            with np.load(folder / 'student.npz') as data:
                images = data['pov']
            assert len(rows) == len(images)
            for row, image in zip(rows, images):
                assert 'ray' in row['provenance']
                labels = targets_from_record(row)
                # The range head uses audited near/far pairs from comparable
                # capture conditions. Legacy hits alone lack verified far hits.
                labels['log_reachable'] = -1
                add(seed, source, row, image, labels)

    for pair_dir in (PAIRS, boundary) if boundary else (PAIRS,):
        assert (pair_dir / 'complete.json').exists()
        index = json.loads((pair_dir / 'selected_index.json').read_text())
        pair_maps = {row['seed'] for row in index}
        if pair_dir == PAIRS:
            assert pair_maps == PAIR_MAPS
        for seed in sorted(pair_maps):
            selected = [row for row in index if row['seed'] == seed]
            with np.load(pair_dir / str(seed) / 'frames.npz') as data:
                assert [row['row'] for row in selected] == data['selected'].tolist()
                images = data['pov'][data['selected']]
            for row, image in zip(selected, images):
                labels = spatial_targets(row['full_ray'], True)
                assert labels == row['targets']
                if pair_dir == boundary and labels['center_log'] == 1:
                    # Scope conditional supervision to genuinely matched wood
                    # near the cutoff. Offset rays can hit a distant second tree.
                    distance = row['full_ray']['distance']
                    if not row['same_target'] or not 3.5 <= distance <= 4.6:
                        labels['log_reachable'] = -1
                add(seed, pair_dir.name, row, image, labels)
    return records


def make_split(records, validation_maps=VALIDATION_MAPS):
    validation = [row for row in records if row[0] in validation_maps]
    validation_hashes = {row[3] for row in validation}
    train_initial = [row for row in records if row[0] not in validation_maps]
    train = [row for row in train_initial if row[3] not in validation_hashes]
    assert {row[0] for row in validation} <= validation_maps
    assert not ({row[0] for row in train} & validation_maps)
    return train, validation, len(train_initial) - len(train)


def pack(rows):
    batch = {'pov': torch.from_numpy(np.stack([row[4] for row in rows]))}
    for name in (*HEADS, 'joint_choppable'):
        batch[name] = torch.tensor([row[5][name] for row in rows])
    return batch


def label_counts(values):
    return {name: int((values == value).sum()) for name, value in
            [('negative', 0), ('positive', 1), ('unknown', -1)]}


def metrics(output, truth):
    known = truth >= 0
    values = truth[known]
    scores = output[known]
    predicted = scores >= THRESHOLD
    tp, fp = int((predicted & (values == 1)).sum()), int((predicted & (values == 0)).sum())
    tn, fn = int((~predicted & (values == 0)).sum()), int((~predicted & (values == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=precision, recall=recall,
                specificity=specificity, balanced_accuracy=balanced,
                brier=float((scores - values).square().mean()) if known.any() else None)


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    probabilities = {name: [] for name in (*HEADS, 'joint_choppable')}
    for images in data['pov'].split(64):
        outputs = model(images)
        for name in HEADS:
            probabilities[name].append(outputs[name + '_logits'].sigmoid())
        probabilities['joint_choppable'].append(outputs['joint_probability'])
    return {name: torch.cat(values) for name, values in probabilities.items()}


def passes_gate(result):
    material, reach, joint = (result[name] for name in (*HEADS, 'joint_choppable'))
    return dict(
        material=(material['precision'] or 0) >= .85 and (material['recall'] or 0) >= .70,
        reach=(reach['recall'] or 0) >= .70 and (reach['specificity'] or 0) >= .70,
        joint=(joint['precision'] or 0) >= .90 and (joint['recall'] or 0) >= .50
        and joint['tp'] + joint['fp'] >= 10,
    )


def main(out, epochs, reach_view='full64', boundary=None):
    torch.set_num_threads(1)
    torch.manual_seed(1211)
    rng = np.random.default_rng(1211)
    rows = load_records(boundary)
    validation_maps = set(VALIDATION_MAPS)
    map_plan = {}
    if boundary:
        manifest = json.loads((boundary / 'manifest.json').read_text())
        map_plan = {int(seed): entry['split'] for seed, entry in manifest['anchors'].items()}
        assert set(map_plan) == set(manifest['seeds']) and set(map_plan.values()) == {'train', 'validation'}
        validation_maps |= {seed for seed, split in map_plan.items() if split == 'validation'}
        assert not (validation_maps & {seed for seed, split in map_plan.items() if split == 'train'})
    train_rows, validation_rows, duplicates = make_split(rows, validation_maps)
    train, dev = pack(train_rows), pack(validation_rows)
    reach_maps = lambda split: sorted({row[0] for row in split if row[5]['log_reachable'] >= 0})
    edge_maps = lambda split: sorted({row[0] for row in split if boundary and row[1] == boundary.name
                                     and row[5]['log_reachable'] >= 0})
    config = dict(
        train_maps=sorted({row[0] for row in train_rows}), validation_maps=sorted({row[0] for row in validation_rows}),
        range_train_maps=reach_maps(train_rows), range_validation_maps=reach_maps(validation_rows),
        boundary_train_maps=edge_maps(train_rows), boundary_validation_maps=edge_maps(validation_rows),
        boundary_map_plan=map_plan, common_epoch_budget=bool(boundary),
        train_frames=len(train_rows), validation_frames=len(validation_rows), removed_train_duplicates=duplicates,
        training_counts={name: label_counts(train[name]) for name in (*HEADS, 'joint_choppable')},
        validation_counts={name: label_counts(dev[name]) for name in (*HEADS, 'joint_choppable')},
        threshold=THRESHOLD, seed=1211, max_epochs=epochs, lr=.0005, patience=7,
        gate=dict(material=dict(precision=.85, recall=.70), reach=dict(recall=.70, specificity=.70),
                  joint=dict(precision=.90, recall=.50, minimum_predictions=10)),
        input='RGB only', reach_view=reach_view,
        split_note='All sources for a map remain in one split. Validation maps were chosen from development terrain.',
        objective='Separate class-balanced BCE losses, unknown labels excluded.',
    )
    for name in HEADS:
        for split in (train, dev):
            assert set(split[name].tolist()) >= {0, 1}, name
    edge_validation = torch.tensor([bool(boundary and row[1] == boundary.name) for row in validation_rows])
    if boundary:
        for subset in (train_rows, validation_rows):
            labels = {row[5]['log_reachable'] for row in subset if row[1] == boundary.name}
            if not {0, 1} <= labels:
                raise ValueError('Boundary cohort needs measured same-target hits on both sides of 4 in each split')
        config['gate']['boundary_reach'] = dict(recall=.70, specificity=.70)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'config.json', config)
    write_json(out / 'data_index.json', {
        split: [dict(map_seed=row[0], source=row[1], row=row[2], frame_sha256=row[3], targets=row[5]) for row in records]
        for split, records in [('train', train_rows), ('validation', validation_rows)]
    })

    model = SpatialWoodModel(reach_view=reach_view)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    class_groups = {name: [torch.where(train[name] == value)[0].numpy() for value in (0, 1)] for name in HEADS}
    best = None
    passing = None
    stale = 0
    history = []
    print('SPATIAL_TRAIN_START', json.dumps(config), flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for _ in range((sum(len(g) for g in class_groups['center_log']) + 31) // 32):
            ids = [np.concatenate([rng.choice(group, 16, replace=True) for group in class_groups[name]]) for name in HEADS]
            images = train['pov'][np.concatenate(ids)].clone()
            flipped = rng.random(len(images)) < .5
            images[flipped] = images[flipped].flip(2)
            outputs = model(images)
            material_loss = F.binary_cross_entropy_with_logits(outputs['center_log_logits'][:32], train['center_log'][ids[0]].float())
            reach_loss = F.binary_cross_entropy_with_logits(outputs['log_reachable_logits'][32:], train['log_reachable'][ids[1]].float())
            loss = material_loss + reach_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append([float(material_loss.detach()), float(reach_loss.detach())])
        probabilities = evaluate(model, dev)
        result = {name: metrics(scores, dev[name]) for name, scores in probabilities.items()}
        per_map = {}
        for seed in config['validation_maps']:
            use = torch.tensor([row[0] == seed for row in validation_rows])
            per_map[seed] = {name: metrics(scores[use], dev[name][use]) for name, scores in probabilities.items()}
        score = sum(result[name]['brier'] for name in HEADS)
        gate = passes_gate(result)
        if boundary:
            scores, labels = probabilities['log_reachable'], dev['log_reachable']
            result['boundary_reach'] = metrics(scores[edge_validation], labels[edge_validation])
            edge = result['boundary_reach']
            gate['boundary_reach'] = (edge['recall'] or 0) >= .70 and (edge['specificity'] or 0) >= .70
        entry = dict(epoch=epoch, train_loss=dict(zip(HEADS, np.mean(losses, axis=0).tolist())),
                     validation=result, validation_per_map=per_map, gate=gate, score=score)
        checkpoint = dict(state_dict=model.state_dict(), config=config, metrics=entry)
        if best is None or score < best['score'] - 1e-5:
            best, stale = entry, 0
            torch.save(checkpoint, out / 'diagnostic.tmp')
            (out / 'diagnostic.tmp').replace(out / 'diagnostic.pt')
        else:
            stale += 1
        if all(gate.values()) and (passing is None or score < passing['score']):
            passing = entry
            torch.save(checkpoint, out / 'eligible.tmp')
            (out / 'eligible.tmp').replace(out / 'eligible.pt')
        history.append(entry)
        write_json(out / 'history.json', history)
        print('SPATIAL_EPOCH', epoch, json.dumps(dict(validation=result, gate=gate)), flush=True)
        if not boundary and stale >= config['patience']:
            break
    write_json(out / 'complete.json', dict(epochs=len(history), accepted_offline=passing is not None,
                                          selected=passing or best, game_tested=False))
    print('SPATIAL_TRAIN_COMPLETE', passing is not None, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--reach-view', choices=['full64', 'center32'], default='full64')
    parser.add_argument('--boundary', type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be at least 1')
    main(args.out, args.epochs, args.reach_view, args.boundary)
