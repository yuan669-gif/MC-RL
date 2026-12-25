"""Calibrate a geometric RGB estimator, then replay the held-out approach pairs."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from train_spatial_wood import ROOT, write_json
from verify_wood_approach import load_trial_rows, read
from wood_trunk_range import PATCHES, estimate_from_local_expansion, estimate_trunk_range, focal_from_turn


DATA = ROOT / 'diagnostics/wood_approach_20261211'
OUT = ROOT / 'diagnostics/wood_trunk_range_20261211'
REACH = 4.5


def frame_at(frames, endpoint):
    return frames[endpoint['frame']]


def run_pair(trial, frames, focal, patch, method):
    start, end = (trial['endpoints'][key] for key in ('stationary', 'after'))
    args = frame_at(frames, start), frame_at(frames, end), start['pose'], end['pose']
    if method == 'local_expansion':
        return estimate_from_local_expansion(*args, patch)
    return estimate_trunk_range(*args, focal, patch)


def calibrate(trials, frames):
    turns = []
    for trial in trials:
        endpoints = trial['endpoints']
        base = endpoints['before']
        for role in ('turn_0', 'turn_1'):
            turn = endpoints[role]
            xyz = lambda endpoint: [endpoint['pose'][key] for key in ('x', 'y', 'z')]
            assert math.dist(xyz(base), xyz(turn)) < .03
            turns.append(focal_from_turn(frame_at(frames, turn), turn['pose'], frame_at(frames, base), base['pose']))
    focal = float(np.median(turns))
    comparison = []
    for method in ('plane_match', 'local_expansion'):
        for patch in PATCHES:
            errors = []
            for trial in trials:
                fit = run_pair(trial, frames, focal, patch, method)
                after = trial['endpoints']['after']
                assert after['same_target'] and after['distance'] is not None
                if fit and not fit['at_search_edge']:
                    errors.append(abs(fit['distance'] - after['distance']))
            unknown = len(trials) - len(errors)
            comparison.append(dict(method=method, patch=patch, mae=float(np.mean(errors)) if errors else None,
                                   unknown=unknown, selection_cost=(sum(errors) + 8 * unknown) / len(trials)))
    choice = min(comparison, key=lambda item: item['selection_cost'])
    return dict(focal=focal, focal_quartiles=np.quantile(turns, [.25, .75]).tolist(), patch=choice['patch'],
                method=choice['method'], map_seeds=sorted({t['seed'] for t in trials}), pairs=len(trials), reach=REACH,
                patch_comparison=comparison)


def counts(rows):
    positives = [row for row in rows if row['after']['truth'] == 1]
    negatives = [row for row in rows if row['after']['truth'] == 0]
    tp = sum(row['prediction'] == 1 for row in positives)
    tn = sum(row['prediction'] == 0 for row in negatives)
    fp = sum(row['prediction'] == 1 for row in negatives)
    fn = sum(row['prediction'] == 0 for row in positives)
    errors = [abs(row['fit']['distance'] - row['after']['distance']) for row in rows
              if row['prediction'] is not None and row['after']['same_target'] and row['after']['distance'] is not None]
    return dict(pairs=len(rows), positives=len(positives), negatives=len(negatives), tp=tp, tn=tn, fp=fp, fn=fn,
                unknown=sum(row['prediction'] is None for row in rows),
                recall=tp / len(positives) if positives else None,
                specificity=tn / len(negatives) if negatives else None,
                mae=float(np.mean(errors)) if errors else None)


def render_focus(rows, frames, patch):
    if not rows:
        return
    w, h = 166, 225
    sheet = Image.new('RGB', (w * 2, h * len(rows) + 23), '#f1f4f7')
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), 'Previous false alarms | patch marked in yellow', fill='#132534')
    for i, row in enumerate(rows):
        y = 23 + h * i
        draw.text((6, y), f"Map {row['seed']} | station {row['requested_range']:.2f}", fill='#132534')
        for j, role in enumerate(('before', 'after')):
            x = 6 + w * j
            endpoint = row[role]
            image = Image.fromarray(frame_at(frames, endpoint)).resize((152, 152), Image.Resampling.NEAREST)
            sheet.paste(image, (x, y + 17))
            px, py = (dim * 152 / 64 for dim in patch)
            draw.rectangle((x + 76 - px, y + 93 - py, x + 76 + px, y + 93 + py), outline='#ffff00')
            draw.text((x, y + 171), f"{role} true {endpoint['distance']:.2f} blocks", fill='#132534')
        fit = row['fit']
        estimate = f"{fit['distance']:.3f} blocks" if fit and fit['distance'] is not None else 'no estimate'
        labels = {0: 'out of reach', 1: 'within reach', None: 'uncertain'}
        draw.text((6, y + 188), f"Fit after: {estimate} | {labels[row['prediction']]}", fill='#132534')
    sheet.save(OUT / 'previous_false_alarms.png')


def main(calibration_only):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read(DATA / 'manifest.json')
    if calibration_only:
        manifest['approach_splits'] = {seed: split for seed, split in manifest['approach_splits'].items()
                                       if split == 'calibration'}
        trials, frames, _ = load_trial_rows(DATA, manifest)
        result = calibrate(trials, frames)
        result['estimator_sha256'] = hashlib.sha256((ROOT / 'wood_trunk_range.py').read_bytes()).hexdigest()
        write_json(OUT / 'calibration.json', result)
        print('TRUNK_RANGE_CALIBRATION', result, flush=True)
        return

    assert read(DATA / 'complete.json')['episodes'] == len(manifest['approach_splits'])
    manifest['approach_splits'] = {seed: split for seed, split in manifest['approach_splits'].items()
                                   if split == 'validation'}
    trials, frames, _ = load_trial_rows(DATA, manifest)
    calibration = read(OUT / 'calibration.json')
    assert calibration['estimator_sha256'] == hashlib.sha256((ROOT / 'wood_trunk_range.py').read_bytes()).hexdigest()
    assert set(calibration['map_seeds']).isdisjoint(t['seed'] for t in trials)
    assert calibration['reach'] == REACH
    old_rows = {(r['seed'], r['endpoints']['after']['row']): r for r in read(DATA / 'verification.json')['trial_scores']}
    rows = []
    for trial in trials:
        start, end = (trial['endpoints'][key] for key in ('stationary', 'after'))
        old_end = old_rows[trial['seed'], end['row']]['endpoints']['after']
        assert old_end['frame_sha256'] == end['frame_sha256']
        fit = run_pair(trial, frames, calibration['focal'], calibration['patch'], calibration['method'])
        prediction = int(fit['distance'] <= REACH) if fit is not None and not fit['at_search_edge'] else None
        rows.append(dict(seed=trial['seed'], requested_range=trial['requested_range'], before=start, after=end,
                         fit=fit, prediction=prediction,
                         previous={model: int(old_end[model]['confirm']) for model in ('center32', 'full64')}))

    summary = counts(rows)
    maps = {seed: counts([r for r in rows if r['seed'] == seed]) for seed in sorted({r['seed'] for r in rows})}
    focus = [r for r in rows if r['seed'] in (33562, 33563) and r['after']['truth'] == 0 and all(r['previous'].values())]
    assert len(focus) == 4
    correct = summary['tp'] + summary['tn']
    baseline_correct = {model: sum(r['previous'][model] == r['after']['truth'] for r in rows)
                        for model in ('center32', 'full64')}
    gates = dict(recall=(summary['recall'] or 0) >= .70, specificity=(summary['specificity'] or 0) >= .70,
                 better_than_previous=correct > max(baseline_correct.values()))
    write_json(OUT / 'validation.json', dict(calibration=calibration, summary=summary, per_map=maps,
                                            previous_correct=baseline_correct, former_false_alarms=focus,
                                            eligible_for_wood_smoke=all(gates.values()), gate=gates, pairs=rows))
    render_focus(focus, frames, calibration['patch'])
    print('TRUNK_RANGE_VALIDATION', dict(summary=summary, per_map=maps, gate=gates), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--calibrate', action='store_true')
    phase.add_argument('--validate', action='store_true')
    main(parser.parse_args().calibrate)
