"""Replay frozen boundary checkpoints and compare distance and engine labels."""

import hashlib
import json
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageDraw

from spatial_wood_model import SpatialWoodModel
from train_spatial_wood import ROOT, THRESHOLD, evaluate, load_records, metrics, pack, write_json
from wood_sensor_schema import spatial_targets


BOUNDARY = ROOT / 'diagnostics/wood_pairs_boundary_20261211'
RUN = ROOT / 'experiments/wood_spatial_boundary_20261211'
OUT = ROOT / 'diagnostics/wood_boundary_errors_20261211'
VIEWS = ('center32', 'full64')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def image_differences(samples, frames):
    pairs = []
    for base in samples:
        if base['yaw_offset'] or base['pitch_offset'] or base['old_reach'] != 1:
            continue
        for other in samples:
            if other['old_reach'] != 0 or base['map_seed'] != other['map_seed']:
                continue
            same_station = base['requested_range'] == other['requested_range']
            centered = other['yaw_offset'] == other['pitch_offset'] == 0
            if not same_station and not centered:
                continue
            a = frames[base['map_seed'], base['row']].astype(np.int16)
            b = frames[other['map_seed'], other['row']].astype(np.int16)
            delta = np.abs(a - b)
            pairs.append(dict(map_seed=base['map_seed'], rows=[base['row'], other['row']],
                              distances=[base['distance'], other['distance']],
                              yaw_offsets=[base['yaw_offset'], other['yaw_offset']],
                              same_station=same_station, center32_mae=float(delta[16:48, 16:48].mean()),
                              full64_mae=float(delta.mean())))
    return pairs


def make_sheet(samples, frames):
    showing = [s for s in samples if s['pitch_offset'] == 0 and
               (abs(s['yaw_offset']) <= 4 or s['engine_reach'] == 0)]
    showing.sort(key=lambda s: (s['requested_range'], s['yaw_offset'], s['pitch_offset']))
    width, height, top = 218, 267, 58
    sheet = Image.new('RGB', (4 * width, top + ((len(showing) + 3) // 4) * height), '#f1f4f7')
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f'Validation map 33402 | frozen reach scores, threshold {THRESHOLD:.2f}', fill='#142233')
    draw.text((10, 27), 'Old = 4-block cutoff | Eng = engine inRange | - = excluded from boundary metric', fill='#142233')
    for i, sample in enumerate(showing):
        x, y = i % 4 * width + 9, i // 4 * height + top
        image = Image.fromarray(frames[sample['map_seed'], sample['row']])
        sheet.paste(image.resize((192, 192), Image.Resampling.NEAREST), (x, y))
        draw.rectangle((x + 48, y + 48, x + 143, y + 143), outline='#ffff00')
        old = sample['old_reach'] if sample['old_reach'] >= 0 else '-'
        draw.text((x, y + 196), f"row {sample['row']}  yaw {sample['yaw_offset']:+g} deg", fill='#142233')
        draw.text((x, y + 213), f"{sample['distance']:.3f} blocks  Old {old}  Eng {sample['engine_reach']}", fill='#142233')
        for j, view in enumerate(VIEWS):
            score = sample['scores'][view]
            predicted = int(score >= THRESHOLD)
            errors = [label for label, key in [('Old', 'old_reach'), ('Eng', 'engine_reach')]
                      if sample[key] >= 0 and predicted != sample[key]]
            note = '  miss: ' + '/'.join(errors) if errors else ''
            draw.text((x, y + 229 + 15 * j), f'{view}  {score:.3f}{note}', fill='#9c2727' if errors else '#142233')
    sheet.save(OUT / 'validation_frames.png')


def main():
    torch.set_num_threads(1)
    index = read_json(RUN / VIEWS[0] / 'data_index.json')
    assert index == read_json(RUN / VIEWS[1] / 'data_index.json')
    indexed = {(r['map_seed'], r['row']): (split, r) for split, rows in index.items()
               for r in rows if r['source'] == BOUNDARY.name}
    records = [r for r in load_records(BOUNDARY) if r[1] == BOUNDARY.name]
    assert len(records) == len(indexed)
    frames = {(r[0], r[2]): r[4] for r in records}
    logs = {seed: [json.loads(line) for line in (BOUNDARY / str(seed) / 'records.jsonl').read_text().splitlines()]
            for seed in {r[0] for r in records}}
    samples = []
    validation_records = []
    for record in records:
        seed, _, row, frame_hash, _, targets = record
        split, item = indexed[seed, row]
        raw = logs[seed][row]
        ray = raw['full_ray']
        assert row == raw['row'] and frame_hash == raw['frame_sha256'] == item['frame_sha256']
        assert targets == item['targets'] and spatial_targets(ray, True) == raw['spatial_targets']
        assert raw['same_target'] == (raw['target_block'] is not None and raw['target_block'] == raw['hit_block'])
        if split == 'validation':
            validation_records.append(record)
        same_log = targets['center_log'] == 1 and raw['same_target']
        samples.append(dict(map_seed=seed, row=row, split=split, frame_sha256=frame_hash,
                            target_block=raw['target_block'], hit_block=raw['hit_block'], state=raw['state'],
                            same_log=same_log, distance=ray.get('distance') if ray else None,
                            old_reach=targets['log_reachable'], four_block=raw['spatial_targets']['log_reachable'],
                            engine_reach=int(ray['inRange']) if same_log and isinstance(ray.get('inRange'), bool) else -1,
                            scores={}, **raw['metadata']))

    validation_samples = [s for s in samples if s['split'] == 'validation']
    old_labels = torch.tensor([s['old_reach'] for s in validation_samples])
    engine_labels = torch.tensor([s['engine_reach'] for s in validation_samples])
    predictions = {}
    for view in VIEWS:
        checkpoint = torch.load(RUN / view / 'diagnostic.pt', map_location='cpu', weights_only=True)
        model = SpatialWoodModel(reach_view=view)
        model.load_state_dict(checkpoint['state_dict'])
        scores = evaluate(model, pack(validation_records))['log_reachable']
        legacy = metrics(scores, old_labels)
        expected = checkpoint['metrics']['validation']['boundary_reach']
        assert all(legacy[k] == expected[k] for k in ('tp', 'fp', 'tn', 'fn'))
        predictions[view] = dict(epoch=checkpoint['metrics']['epoch'], legacy=legacy,
                                 engine_same_rows=metrics(scores, engine_labels.masked_fill(old_labels < 0, -1)),
                                 engine_all_matched=metrics(scores, engine_labels))
        for sample, score in zip(validation_samples, scores.tolist()):
            sample['scores'][view] = score

    counts = {seed: dict(Counter(f"old={s['old_reach']} engine={s['engine_reach']}" for s in samples
                                if s['map_seed'] == seed)) for seed in sorted(logs)}
    report = dict(counts=counts, checkpoints=predictions, frames=samples,
                  cross_cutoff_image_differences=image_differences(samples, frames))
    write_json(OUT / 'audit.json', report)
    make_sheet([s for s in validation_samples if s['same_log']], frames)
    print(json.dumps({'counts': counts, 'checkpoints': predictions}, indent=2))


if __name__ == '__main__':
    main()
