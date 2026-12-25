"""Replay a frozen reach head and probe its sensitivity to image context."""

import json
from pathlib import Path

import numpy as np
import torch

from spatial_wood_model import SpatialWoodModel
from train_spatial_wood import PAIRS, metrics


ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'experiments/wood_spatial_20261211/training'
OUT = ROOT / 'diagnostics/wood_reach_audit_20261211'


def score(model, images):
    with torch.inference_mode():
        return model(torch.from_numpy(np.stack(images)))['log_reachable_logits'].sigmoid()


def describe(values):
    return dict(count=len(values), min=float(values.min()), median=float(values.median()), max=float(values.max()))


def replay():
    torch.set_num_threads(1)
    saved = torch.load(RUN / 'diagnostic.pt', map_location='cpu', weights_only=True)
    model = SpatialWoodModel(reach_view=saved['config'].get('reach_view', 'full64')).eval()
    model.load_state_dict(saved['state_dict'])
    index = json.loads((PAIRS / 'selected_index.json').read_text())
    report = {'epoch': saved['metrics']['epoch'], 'maps': {}, 'context_swaps': []}
    centers = {}
    for seed in sorted({row['seed'] for row in index}):
        records = [row for row in index if row['seed'] == seed and row['targets']['log_reachable'] >= 0]
        with np.load(PAIRS / str(seed) / 'frames.npz') as data:
            frames = data['pov'][[row['row'] for row in records]]
        labels = torch.tensor([row['targets']['log_reachable'] for row in records])
        scores = score(model, frames)
        positives, negatives = scores[labels == 1], scores[labels == 0]
        diff = positives[:, None] - negatives
        auc = float(((diff > 0).float() + .5 * (diff == 0)).mean())
        report['maps'][seed] = dict(metrics=metrics(scores, labels), auc=auc,
                                   reachable=describe(positives), far=describe(negatives), centered=[])
        for row, frame, value in zip(records, frames, scores.tolist()):
            meta = row['metadata']
            if row['same_target'] and meta['yaw_offset'] == meta['pitch_offset'] == 0:
                centers[(seed, meta['requested_range'])] = frame
                report['maps'][seed]['centered'].append(dict(distance=row['full_ray']['distance'], score=value))
        if seed in saved['config']['range_validation_maps']:
            assert metrics(scores, labels) == saved['metrics']['validation']['log_reachable'] or all(
                metrics(scores, labels)[key] == saved['metrics']['validation']['log_reachable'][key]
                for key in ('tp', 'fp', 'tn', 'fn'))

    # Synthetic combinations measure output sensitivity only. The composite
    # has no physical range label. Patches are always centered at 32/32.
    for requested in (2.5, 3.8, 5.5):
        original = centers[(33425, requested)]
        for donor_seed in (33401, 33424):
            donor = centers[(donor_seed, requested)]
            for side in (24, 32, 40):
                center = slice((64 - side) // 2, (64 + side) // 2)
                surrounding_swap, core_swap = donor.copy(), original.copy()
                surrounding_swap[center, center] = original[center, center]
                core_swap[center, center] = donor[center, center]
                before, replace_surroundings, replace_core, pure_donor = score(
                    model, [original, surrounding_swap, core_swap, donor]).tolist()
                report['context_swaps'].append(dict(requested_range=requested, donor=donor_seed, center_width=side,
                    original=before, replace_surroundings=replace_surroundings, replace_core=replace_core,
                    donor_score=pure_donor))
    OUT.mkdir(exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['maps'], indent=2))
    print('CENTER_32_SWAPS', json.dumps([row for row in report['context_swaps'] if row['center_width'] == 32]))


if __name__ == '__main__':
    replay()
