"""Select a coarse proximity cue on complete, map-disjoint near/far samples."""

import hashlib

import numpy as np
import torch

from train_spatial_wood import ROOT, write_json
from verify_wood_approach import read
from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal


SOURCE = ROOT / 'diagnostics/wood_pairs_anchored_20261211'
OUT = ROOT / 'diagnostics/wood_close_20261211'
CALIBRATION_MAPS = (33401, 33424)
VALIDATION_MAPS = (33425,)


def statistics(rows, cue, threshold):
    positives = [row for row in rows if row['distance'] <= 3.0]
    negatives = [row for row in rows if row['distance'] >= 4.0]
    tp = sum(row['cues'][cue] >= threshold for row in positives)
    tn = sum(row['cues'][cue] < threshold for row in negatives)
    return dict(near=len(positives), far=len(negatives), near_accepted=tp, far_rejected=tn,
                recall=tp / len(positives), specificity=tn / len(negatives))


def choose(rows):
    options = []
    for key in rows[0]['cues']:
        if key == 'material':
            continue
        values = sorted({row['cues'][key] for row in rows})
        thresholds = [(lo + hi) / 2 for lo, hi in zip(values, values[1:])]
        for threshold in thresholds:
            stats = statistics(rows, key, threshold)
            score = (min(stats['recall'], stats['specificity']), stats['specificity'], stats['recall'])
            options.append((score, key, threshold))
    _, key, threshold = max(options)
    return key, threshold


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    model = FrozenTrunkSignal(ROOT / CHECKPOINT_SOURCE)
    index = read(SOURCE / 'selected_index.json')
    rows = []
    for seed in (*CALIBRATION_MAPS, *VALIDATION_MAPS):
        selected = [row for row in index if row['seed'] == seed and row['same_target']]
        with np.load(SOURCE / str(seed) / 'frames.npz') as payload:
            images = payload['pov']
        for sample in selected:
            row = sample['row']
            image = images[row]
            assert sample['frame_sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
            rows.append(dict(seed=seed, row=row, distance=sample['full_ray']['distance'],
                             yaw_offset=sample['metadata']['yaw_offset'], pitch_offset=sample['metadata']['pitch_offset'],
                             cues=model.measure(image)))
    # Calibration uses already centered frames, the starting condition of the
    # motion test. Off-axis same-block views are reported separately.
    centered = [row for row in rows if row['yaw_offset'] == row['pitch_offset'] == 0]
    calibration = [row for row in centered if row['seed'] in CALIBRATION_MAPS]
    held_out = [row for row in centered if row['seed'] in VALIDATION_MAPS]
    cue, threshold = choose(calibration)
    report = dict(cue=cue, threshold=threshold, checkpoint=CHECKPOINT_SOURCE,
                  calibration_maps=CALIBRATION_MAPS, validation_maps=VALIDATION_MAPS,
                  calibration=statistics(calibration, cue, threshold), centered_validation=statistics(held_out, cue, threshold),
                  all_validation=statistics([r for r in rows if r['seed'] in VALIDATION_MAPS], cue, threshold),
                  centered=centered, rows=rows, fitted_weights=False)
    write_json(OUT / 'visual_signal.json', report)
    print('WOOD_CLOSE_SIGNAL', cue, threshold, report['calibration'], report['centered_validation'],
          report['all_validation'], flush=True)


if __name__ == '__main__':
    main()
