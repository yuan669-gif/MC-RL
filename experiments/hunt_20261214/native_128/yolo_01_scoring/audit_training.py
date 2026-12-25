"""Why did the frozen model not learn the 96 FIT red-phase sheep frames?

This is an offline audit, not a retraining: it reproduces the sampler counts
from yolo_data.py/train_yolo.py, measures exposed composition, audits labels,
and evaluates the frozen checkpoint on the FIT raw frames (train-fit, not a
held-out result).
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CLASSES, CUT, FIT, PREY, box, center, infer_cells, load_net, overlaps,
    seed_frames, select_candidates,
)
sys.path.insert(0, str(HERE.parents[1]))
from yolo_data import EXTRA, FIT as DATA_FIT, PUBLIC, SceneSampler, box as ybox, local  # noqa: E402

HUNT = HERE.parents[1]
CONFIG = json.loads((HERE.parent / 'yolo_01' / 'config.json').read_text())
SPRITE_COUNTS = CONFIG['sprites']
EPOCHS, STEPS, BATCH = CONFIG['epochs'], CONFIG['steps'], CONFIG['batch']


def raw_and_sprite_counts():
    raw = Counter()
    local_sprites = Counter()
    backgrounds = Counter()
    for im, m, k, seed, band in local(DATA_FIT):
        if k < 0:
            backgrounds[band] += 1
        else:
            cls = CLASSES[k] if k < len(CLASSES) else str(k)
            raw[(cls, band)] += 1
            if m is not None:
                x, y, u, v = ybox(m)
                if min(u - x, v - y) >= 4 and m.sum() >= .18 * (u - x) * (v - y):
                    local_sprites[(cls, band)] += 1
    public = Counter()
    with np.load(PUBLIC) as z:
        for im, m, name in zip(z['pov'], z['mask'], z['species']):
            x, y, u, v = ybox(m)
            if min(u - x, v - y) >= 4 and m.sum() >= .18 * (u - x) * (v - y):
                public[str(name)] += 1
    extra = Counter()
    with np.load(EXTRA, allow_pickle=True) as z:
        for im, m, name in zip(z['pov'], z['mask'], z['species']):
            x, y, u, v = ybox(m)
            if min(u - x, v - y) >= 4 and m.sum() >= .18 * (u - x) * (v - y):
                extra['other' if str(name) != 'wolf' else 'wolf'] += 1
    return raw, local_sprites, public, extra, backgrounds


def exposure(raw, local_sprites, public, extra, backgrounds):
    # Class-level sprite pools excluding the 9210-9212 empty backgrounds.
    sheep_sprites = local_sprites[('sheep', 'red_phase')] + \
        sum(v for (cls, band), v in local_sprites.items() if cls == 'sheep' and band != 'red_phase') + public['sheep']
    red_sprites = local_sprites[('sheep', 'red_phase')]
    sheep_raw = sum(v for (cls, band), v in raw.items() if cls == 'sheep')
    red_raw = raw[('sheep', 'red_phase')]
    p_raw_red = .30 * (1 / 3) * (red_raw / sheep_raw)
    n_probs = [.24, .34, .29, .13]  # 0..3 objects; from yolo_data.SceneSampler
    p_sheep_class = .24
    p_sprite_red = red_sprites / sheep_sprites
    comp_any = 1 - sum(p * (1 - p_sheep_class * p_sprite_red) ** n for n, p in enumerate(n_probs))
    p_sample_red = p_raw_red + .70 * comp_any
    expected_objects_red = p_raw_red + .70 * sum(n * p for n, p in enumerate(n_probs)) * p_sheep_class * p_sprite_red
    expected_sheep_objects = .30 * (1 / 3) + .70 * sum(n * p for n, p in enumerate(n_probs)) * p_sheep_class
    total_samples = EPOCHS * STEPS * BATCH
    return dict(
        raw_red=red_raw, raw_sheep=sheep_raw, red_sprite_share_of_sheep=red_sprites / sheep_sprites,
        p_raw_branch_is_red_sheep=p_raw_red,
        p_composite_has_red_sheep=comp_any,
        p_sample_has_red_sheep=p_sample_red,
        expected_red_objects_per_sample=expected_objects_red,
        expected_sheep_objects_per_sample=expected_sheep_objects,
        red_share_of_sheep_object_exposures=expected_objects_red / expected_sheep_objects,
        training_samples=total_samples,
        expected_red_sheep_object_exposures=expected_objects_red * total_samples,
        expected_samples_with_red_sheep=p_sample_red * total_samples,
        note='exact expectation from yolo_data.SceneSampler probabilities; counts include raw-direct and composite sprites',
    )


def evaluate_fit(net):
    records = []
    pred_rows = []
    for seed in FIT:
        s = seed_frames(seed)
        for start in range(0, len(s['images']), 16):
            cells = infer_cells(net, torch.from_numpy(s['images'][start:start + 16]))
            for j, (b, o, p) in enumerate(cells):
                i = start + j
                if s['species'][i] not in ('cow', 'pig', 'sheep'):
                    continue
                mask = s['masks'][i]
                c1_all = select_candidates(b, o, p, 'max')
                c1 = [c for c in c1_all if c['all_kind'] in PREY]
                c2 = select_candidates(b, o, p, 'prey')
                rec = dict(seed=seed, index=i, species=s['species'][i], group=s['groups'][i],
                           mask=mask, cands1=c1, cands2=c2)
                records.append(rec)
                if s['groups'][i] == 'red_phase':
                    pred_rows.append(dict(seed=seed, index=i, tick=s['ticks'][i], pose=s['poses'][i],
                                          s1_score=float(c1[0]['score']) if c1 else 0.,
                                          s1_kind=CLASSES[c1[0]['all_kind']] if c1 else '',
                                          s2_score=float(c2[0]['score']) if c2 else 0.,
                                          s2_kind=CLASSES[c2[0]['prey_kind']] if c2 else '',
                                          s2_all_kind=CLASSES[c2[0]['all_kind']] if c2 else '',
                                          s2_probs=c2[0]['probs'] if c2 else None,
                                          mask_area=int(mask.sum())))
    metrics = []
    for name, pred in [
        ('cow', lambda r: r['species'] == 'cow'),
        ('pig', lambda r: r['species'] == 'pig'),
        ('normal_sheep', lambda r: r['species'] == 'sheep' and r['group'] != 'red_phase'),
        ('red_sheep', lambda r: r['group'] == 'red_phase'),
    ]:
        sub = [r for r in records if pred(r)]
        row = dict(group=name, n=len(sub))
        for scheme, key in ((1, 'cands1'), (2, 'cands2')):
            top = [r[key][0] for r in sub if r[key]]
            presence = 0
            strict = 0
            for r, c in zip([r for r in sub if r[key]], top):
                x, y = center(c['box'])
                loc = overlaps(r['mask'], x, y)
                ok = bool(loc and c['score'] >= CUT)
                presence += ok
                strict += bool(ok and (CLASSES[c['all_kind']] if scheme == 1 else CLASSES[c['prey_kind']]) == r['species'])
            row[f's{scheme}_presence'] = presence
            row[f's{scheme}_strict'] = strict
        metrics.append(row)
    probs = np.array([r['s2_probs'] for r in pred_rows if r['s2_probs'] is not None])
    red = dict(
        n=len(pred_rows),
        unique_pose_sequences=len(set((r['seed'], r['pose']) for r in pred_rows)),
        frames_per_pose=dict(Counter(Counter((r['seed'], r['pose']) for r in pred_rows).values())),
        mask_area_median=float(np.median([r['mask_area'] for r in pred_rows])),
        mask_area_q10=float(np.quantile([r['mask_area'] for r in pred_rows], .1)),
        mask_area_q90=float(np.quantile([r['mask_area'] for r in pred_rows], .9)),
        s2_class_prob_mean={k: float(v) for k, v in zip(CLASSES, probs.mean(0))} if len(probs) else {},
        s2_class_prob_median={k: float(v) for k, v in zip(CLASSES, np.median(probs, 0))} if len(probs) else {},
        s2_argmax_counts=dict(Counter(r['s2_kind'] for r in pred_rows)),
    )
    return records, metrics, red, pred_rows


def montage(records, pred_rows):
    # Pick 12 red-phase frames across three seeds and distinct poses.
    chosen = []
    for seed in (9010, 9011, 9012):
        poses = {}
        for r in pred_rows:
            if r['seed'] == seed:
                poses.setdefault(r['pose'], r)
        for pose in sorted(poses)[:4]:
            chosen.append(poses[pose])
    tile, label_h, cols = 192, 38, 4
    out = Image.new('RGB', (cols * tile, (len(chosen) + cols - 1) // cols * (tile + label_h)), '#14202c')
    draw = ImageDraw.Draw(out)
    data = defaultdict(list)
    for seed in FIT:
        s = seed_frames(seed)
        for r in pred_rows:
            if r['seed'] == seed:
                data[seed] = s
                break
    for j, pr in enumerate(chosen):
        s = data[pr['seed']]
        im = s['images'][pr['index']]
        mask = s['masks'][pr['index']]
        x0, y0 = (j % cols) * tile, (j // cols) * (tile + label_h)
        sc = tile / 128
        arr = np.asarray(Image.fromarray(im).resize((tile, tile), Image.NEAREST)).copy()
        mm = np.asarray(Image.fromarray((mask.astype(np.uint8) * 255)).resize(
            (tile, tile), Image.NEAREST)) > 0
        arr[mm] = (arr[mm] * .45 + np.array([0, 255, 80]) * .55).astype(np.uint8)
        out.paste(Image.fromarray(arr), (x0, y0))
        if pr['s2_probs'] is not None:
            # s2 top box not stored here; use s1/s2 score text only.
            pass
        draw.text((x0 + 2, y0 + tile + 2),
                  f"FIT {pr['seed']} pose {pr['pose']} tick {pr['tick']} area {pr['mask_area']}", fill='white')
        draw.text((x0 + 2, y0 + tile + 20),
                  f"s1 {pr['s1_kind']} {pr['s1_score']:.2f} / s2 {pr['s2_kind']} {pr['s2_score']:.2f}",
                  fill='#ffbd6b')
    out.save(HERE / 'fit_redphase_examples.png')


def main():
    net, saved = load_net()
    raw, local_sprites, public, extra, backgrounds = raw_and_sprite_counts()
    sprites = {}
    for cls in CLASSES:
        sprites[cls] = sum(v for (c, _), v in local_sprites.items() if c == cls) + public.get(cls, 0) + extra.get(cls, 0)
    backgrounds_total = sum(backgrounds.values()) + len(np.load(PUBLIC)['background'])
    assert sprites == SPRITE_COUNTS, (sprites, SPRITE_COUNTS)
    assert backgrounds_total == CONFIG['backgrounds'], (backgrounds_total, CONFIG['backgrounds'])
    exp = exposure(raw, local_sprites, public, extra, backgrounds)
    records, metrics, red, pred_rows = evaluate_fit(net)
    audit = dict(
        config=dict(epochs=EPOCHS, steps=STEPS, batch=BATCH, parameters=CONFIG['parameters'],
                    fit=DATA_FIT, seed=CONFIG['seed']),
        raw_counts={f'{k[0]}/{k[1]}': v for k, v in sorted(raw.items())},
        local_sprite_counts={f'{k[0]}/{k[1]}': v for k, v in sorted(local_sprites.items())},
        public_sprite_counts=dict(public), extra_sprite_counts=dict(extra),
        sprites=sprites, backgrounds=dict(backgrounds), backgrounds_total=backgrounds_total,
        exposure=exp, fit_metrics=metrics, red_phase_fit=red,
        note='FIT evaluation is train-set raw-frame fit, not held-out.  The checkpoint is epoch 17; '
             'no per-epoch red-phase metric was saved.',
    )
    (HERE / 'training_audit.json').write_text(json.dumps(audit, indent=2))
    with (HERE / 'fit_group_metrics.csv').open('w', newline='') as f:
        keys = ['group', 'n', 's1_presence', 's1_strict', 's2_presence', 's2_strict']
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in metrics:
            w.writerow({k: r.get(k) for k in keys})
    with (HERE / 'fit_redphase_predictions.csv').open('w', newline='') as f:
        rows = [dict(seed=r['seed'], index=r['index'], tick=r['tick'], pose=r['pose'],
                     s1_score=r['s1_score'], s1_kind=r['s1_kind'], s2_score=r['s2_score'],
                     s2_kind=r['s2_kind'], s2_all_kind=r['s2_all_kind'],
                     p_cow=r['s2_probs'][0], p_pig=r['s2_probs'][1], p_sheep=r['s2_probs'][2],
                     p_wolf=r['s2_probs'][3], p_other=r['s2_probs'][4], mask_area=r['mask_area'])
                for r in pred_rows if r['s2_probs'] is not None]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    montage(records, pred_rows)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
