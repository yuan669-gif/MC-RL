"""Evaluate one fixed forward probe with frozen RGB checkpoints and engine truth."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from spatial_wood_model import SpatialWoodModel
from train_spatial_wood import ROOT, THRESHOLD, evaluate, metrics, write_json
from wood_sensor_schema import spatial_targets


VIEWS = ('center32', 'full64')
ENDPOINTS = ('before', 'stationary', 'after')
CHECKPOINTS = ROOT / 'experiments/wood_spatial_boundary_20261211'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def frame_labels(ray):
    return spatial_targets(ray, True, reach_rule='engine')


def export_prior_labels(out, splits):
    records = []
    for name in ('wood_pairs_anchored_20261211', 'wood_pairs_boundary_20261211'):
        index = read(ROOT / 'diagnostics' / name / 'selected_index.json')
        for row in index:
            targets = frame_labels(row['full_ray'])
            records.append(dict(source=name, seed=row['seed'], row=row['row'], frame_sha256=row['frame_sha256'],
                                split=splits.get(row['seed'], 'archive'), same_target=row['same_target'],
                                full_ray=row['full_ray'], targets=targets, previous_targets=row['targets']))
    pairs = [row for row in records if row['same_target'] and row['targets']['log_reachable'] >= 0]
    write_json(out / 'engine_relabels.json', {
        'labels': records, 'same_target_counts': dict(Counter(row['targets']['log_reachable'] for row in pairs)),
        'same_target_changed': sum(r['targets']['log_reachable'] != r['previous_targets']['log_reachable'] for r in pairs),
    })


def location(row):
    return tuple(row['state'][axis] for axis in ('x', 'y', 'z'))


def truth(row):
    labels = frame_labels(row['full_ray'])
    if row['same_target']:
        return labels['log_reachable']
    return 0


def load_trial_rows(out, manifest):
    trials, frames, coverage = [], [], []
    move_ticks = manifest['approach_ticks']
    settle_ticks = manifest['approach_settle_ticks']
    for seed, split in manifest['approach_splits'].items():
        folder = out / seed
        info = read(folder / 'result.json')
        assert info['split'] == split and info['seed'] == int(seed)
        coverage.append(dict(seed=int(seed), split=split, count=len(info['trials']), reason=info['reason']))
        if not info['trials']:
            continue
        rows = [json.loads(line) for line in (folder / 'records.jsonl').read_text().splitlines()]
        with np.load(folder / 'frames.npz') as data:
            images = data['pov']
            selected = set(data['selected'].tolist())
        assert len(rows) == len(images)
        for trial in info['trials']:
            before, stationary, after = (trial[key] for key in ENDPOINTS)
            assert stationary - before == after - stationary == move_ticks + settle_ticks
            assert all(row['phase'] == 'approach_wait' for row in rows[before + 1:stationary + 1])
            moves = rows[stationary + 1:stationary + move_ticks + 1]
            assert all(r['phase'] == 'approach_move' and r['action']['forward'] == r['action']['sneak'] == 1 for r in moves)
            assert all(r['action']['camera'] == [0, 0] and r['action']['attack'] == 0 for r in rows[before + 1:after + 1])
            assert math.dist(location(rows[before]), location(rows[stationary])) < .03
            endpoints = {}
            for name, i in [(key, trial[key]) for key in ENDPOINTS] + [
                    (f'turn_{j}', i) for j, i in enumerate(trial['turn_rows'])]:
                row = rows[i]
                assert row['row'] == i and i in selected
                assert row['target_block'] == info['target_block']
                assert row['same_target'] == (row['hit_block'] == info['target_block'])
                assert frame_labels(row['full_ray']) == row['spatial_targets']
                assert row['frame_sha256'] == hashlib.sha256(images[i].tobytes()).hexdigest()
                ray = row['full_ray'] or {}
                endpoints[name] = dict(row=i, frame=len(frames), truth=truth(row), same_target=row['same_target'],
                                       distance=ray.get('distance'), in_range=ray.get('inRange'), hit=ray.get('type'),
                                       pose={key: row['state'][key] for key in ('x', 'y', 'z', 'yaw', 'pitch')},
                                       frame_sha256=row['frame_sha256'])
                frames.append(images[i])
            trials.append(dict(seed=int(seed), split=split, target_block=info['target_block'],
                               requested_range=trial['requested_range'], endpoints=endpoints,
                               displacement=math.dist(location(rows[stationary]), location(rows[after]))))
    return trials, frames, coverage


def score_trials(trials, frames):
    batch = {'pov': torch.from_numpy(np.stack(frames))}
    for view in VIEWS:
        saved = torch.load(CHECKPOINTS / view / 'diagnostic.pt', map_location='cpu', weights_only=True)
        model = SpatialWoodModel(reach_view=view)
        model.load_state_dict(saved['state_dict'])
        scores = evaluate(model, batch)
        for trial in trials:
            for endpoint in trial['endpoints'].values():
                idx = endpoint['frame']
                material = float(scores['center_log'][idx])
                reach = float(scores['log_reachable'][idx])
                endpoint[view] = dict(material=material, reach=reach,
                                      single=material >= THRESHOLD and reach >= THRESHOLD)
            endpoints = trial['endpoints']
            material_before = endpoints['before'][view]['material'] >= THRESHOLD
            for role in ('stationary', 'after'):
                endpoint = endpoints[role][view]
                endpoint['confirm'] = material_before and endpoint['single']


def compare(trials, view):
    candidates = {'single_before': ('before', 'single'), 'confirm_wait': ('stationary', 'confirm'),
                  'single_after': ('after', 'single'), 'confirm_approach': ('after', 'confirm')}
    result = {}
    for name, (role, key) in candidates.items():
        rows = [trial['endpoints'][role] for trial in trials]
        scores = torch.tensor([row[view][key] for row in rows], dtype=torch.float32)
        labels = torch.tensor([row['truth'] for row in rows])
        result[name] = metrics(scores, labels)
    return result


def transitions(trials):
    counts = Counter()
    for trial in trials:
        before = trial['endpoints']['stationary']
        after = trial['endpoints']['after']
        counts[f"{before['truth']}->{after['truth']}"] += 1
        if before['same_target'] and after['same_target']:
            counts[f"same_target:{before['truth']}->{after['truth']}"] += 1
    return dict(counts)


def approach_errors(trials, view):
    counts = Counter()
    for trial in trials:
        before = trial['endpoints']['before'][view]
        after = trial['endpoints']['after']
        score = after[view]
        if after['truth'] == 1 and not score['confirm']:
            missing = [name for name, value in [('before_material', before['material']),
                                                  ('after_material', score['material']),
                                                  ('after_reach', score['reach'])] if value < THRESHOLD]
            counts['+'.join(missing)] += 1
    return dict(counts)


def gate(by_map, overall, split):
    # Selected before looking at results. Use the existing 70% criterion for both classes.
    candidate = overall['confirm_approach']
    wait = overall['confirm_wait']
    single = overall['single_after']
    balanced = candidate['balanced_accuracy']
    qualified_maps = [seed for seed, stats in by_map.items() if split[seed] == 'validation' and
                      stats['center32']['confirm_approach']['balanced_accuracy'] is not None]
    return dict(two_validation_maps_with_both_classes=len(qualified_maps) >= 2,
                reach_recall=(candidate['recall'] or 0) >= .70,
                reject_unreachable=(candidate['specificity'] or 0) >= .70,
                better_than_wait=balanced is not None and wait['balanced_accuracy'] is not None and
                balanced > wait['balanced_accuracy'],
                fewer_wrong_decisions_than_wait=candidate['fp'] + candidate['fn'] < wait['fp'] + wait['fn'],
                confirmation_preserves_accuracy=balanced is not None and single['balanced_accuracy'] is not None and
                balanced >= single['balanced_accuracy'])


def render_examples(out, trials, frames):
    examples = []
    for seed in sorted({t['seed'] for t in trials if t['split'] == 'validation'}):
        group = [trial for trial in trials if trial['seed'] == seed]
        for before, after in ((0, 1), (0, 0)):
            matching = [t for t in group if t['endpoints']['stationary']['truth'] == before and
                        t['endpoints']['after']['truth'] == after and t['endpoints']['after']['same_target']]
            if matching:
                examples.append(matching[0])
    if not examples:
        return
    width, height, top = 166, 205, 42
    canvas = Image.new('RGB', (width * 3, top + height * len(examples)), '#f1f4f7')
    draw = ImageDraw.Draw(canvas)
    titles = ('Initial frame', 'Wait 14 ticks', 'Move 4, settle 10 ticks')
    for j, title in enumerate(titles):
        draw.text((j * width + 6, 8), title, fill='#132534')
    for i, trial in enumerate(examples):
        y = top + i * height
        draw.text((6, y - 14), f"Map {trial['seed']} | target {tuple(trial['target_block'])}", fill='#132534')
        for j, phase in enumerate(ENDPOINTS):
            x = j * width + 6
            row = trial['endpoints'][phase]
            frame = Image.fromarray(frames[row['frame']]).resize((152, 152), Image.Resampling.NEAREST)
            canvas.paste(frame, (x, y))
            prediction = row['center32']['confirm' if phase != 'before' else 'single']
            draw.text((x, y + 155), f"{row['distance']:.2f} blocks | truth {row['truth']}", fill='#132534')
            draw.text((x, y + 171), f"center32 says {int(prediction)}", fill='#952827' if prediction != row['truth'] else '#132534')
    canvas.save(out / 'paired_examples.png')


def main(out, relabel_only):
    torch.set_num_threads(1)
    manifest = read(out / 'manifest.json')
    splits = {int(seed): split for seed, split in manifest['approach_splits'].items()}
    assert set(splits.values()) == {'calibration', 'validation'} and manifest['reach_rule'] == 'engine'
    export_prior_labels(out, splits)
    if relabel_only:
        return
    assert read(out / 'complete.json')['episodes'] == len(splits)
    trials, frames, coverage = load_trial_rows(out, manifest)
    if frames:
        score_trials(trials, frames)
        render_examples(out, trials, frames)
    per_map = {seed: {view: compare([t for t in trials if t['seed'] == seed], view) for view in VIEWS}
               for seed in splits}
    reports = {split: {view: compare([t for t in trials if t['split'] == split], view) for view in VIEWS}
               for split in set(splits.values())}
    gate_results = gate(per_map, reports['validation']['center32'], splits)
    for row in coverage:
        row['transitions'] = transitions(t for t in trials if t['seed'] == row['seed'])
    validation = [t for t in trials if t['split'] == 'validation']
    report = dict(training=False, coverage=coverage, trial_count=len(trials), per_map=per_map,
                  per_split=reports, primary='center32', threshold=THRESHOLD, gate=gate_results,
                  validation_miss_breakdown={view: approach_errors(validation, view) for view in VIEWS},
                  eligible_for_wood_smoke=all(gate_results.values()), trial_scores=trials)
    write_json(out / 'verification.json', report)
    print('WOOD_APPROACH_VERIFY', json.dumps(dict(coverage=coverage, validation=reports['validation'],
                                                  gate=gate_results, eligible=report['eligible_for_wood_smoke'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--relabel-only', action='store_true')
    args = parser.parse_args()
    main(args.out, args.relabel_only)
