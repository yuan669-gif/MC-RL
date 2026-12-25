"""Independent frozen-weight verification and failure attribution for YOLO 01.

Run from anywhere with the mc environment:
    python experiments/hunt_20261214/native_128/yolo_01_review/review_holdout.py

Only the already published TEST/CAL splits are read.  No course frame is used
to select or tune anything here.
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    CHECKPOINT, CLASSES, CUT, HUNT, NATIVE, box, center, infer_details,
    load_net, overlaps, sha256, verify_detector,
)
from yolo_data import CAL, TEST, local  # noqa: E402

OUT = HERE
OLD_SCORES = NATIVE / 'decision_review' / 'scores.csv'
VALIDATION = NATIVE / 'yolo_01' / 'validation.json'
MINIMUM = .05
KEY_SPECIES = ('cow', 'pig', 'sheep')


def read_old():
    with OLD_SCORES.open() as stream:
        return list(csv.DictReader(stream))


def old_for_test(old_rows):
    """Align old rows to local(TEST).

    score.csv was written in records() order: TEST then REPLAY then edge.TEST.
    For TEST that is 9030, 9031, 9230, 9231.  We verify every truth label.
    """
    rows = [r for r in old_rows if int(r['seed']) in TEST]
    return rows


def metrics(rows, cut):
    """Verbatim copy of train_yolo.metrics over post-NMS top-prey records."""
    counts, hits, box50, hard = Counter(), Counter(), Counter(), Counter()
    for r in rows:
        key = r['key']
        counts[key] += 1
        if r['score'] < cut:
            continue
        if key in CLASSES:
            if r['kind'] == key:
                hits[key] += int(r['localized'])
                if 'iou' in r:
                    box50[key] += int(r['iou'] >= .5)
        else:
            hits[key] += 1
            if key == 'hard':
                hard[r['band']] += 1
    rates = {key: hits[key] / counts[key] for key in KEY_SPECIES + ('empty', 'hard')}
    utility = sum(rates[k] for k in KEY_SPECIES) / 3 - 1.5 * rates['empty'] - rates['hard']
    detail = dict(
        cut=cut, counts=dict(counts), hits_or_fp={k: hits[k] for k in ('cow', 'pig', 'sheep', 'empty', 'hard')},
        rates=rates, hard_fp_by_band=dict(hard),
    )
    if 'iou' in rows[0]:
        detail['typed_iou50'] = {k: box50[k] for k in KEY_SPECIES}
        utility += .15 * sum(box50[k] / counts[k] for k in KEY_SPECIES) / 3
        detail['utility'] = utility
    return detail


def evaluate_items(net, items, verify_batches=1):
    rows = []
    verify_done = 0
    for start in range(0, len(items), 16):
        chunk = items[start:start + 16]
        images = np.stack([x[0] for x in chunk])
        import torch
        tensor = torch.from_numpy(images)
        details = infer_details(net, tensor)
        if verify_done < verify_batches:
            verify_detector(net, tensor)
            verify_done += 1
        for offset, ((im, mask, k, seed, band), item) in enumerate(zip(chunk, details)):
            post = item['post']
            prey = [b for b in post if int(b[5]) < 3]
            top = prey[0] if prey else None
            truth = CLASSES[k] if k >= 0 else ('hard' if seed >= 9200 else 'empty')
            localized = bool(top is not None and k >= 0 and overlaps(mask, *center(top[:4])))
            iou_val = 0.0
            if top is not None and k >= 0:
                from common import iou_np
                iou_val = iou_np(top[:4], box(mask))
            any_top = bool(top is not None and top[4] >= CUT and k >= 0 and overlaps(mask, *center(top[:4])))
            any_box = False
            any_box_kind = ''
            any_box_score = 0.0
            any_box_xyxy = None
            if k >= 0:
                for b in prey:
                    if b[4] >= CUT and overlaps(mask, *center(b[:4])):
                        any_box = True
                        if b[4] > any_box_score:
                            any_box_score = float(b[4])
                            any_box_kind = CLASSES[int(b[5])]
                            any_box_xyxy = [float(v) for v in b[:4]]
            rows.append(dict(
                index=start + offset,
                seed=int(seed), band=str(band), truth=truth, k=int(k), mask_box=box(mask) if k >= 0 else None,
                top_kind=CLASSES[int(top[5])] if top is not None else '',
                top_score=float(top[4]) if top is not None else 0.0,
                top_xyxy=[float(v) for v in top[:4]] if top is not None else None,
                top_localized=localized, top_iou=iou_val,
                any_top_localized=any_top, any_box_localized=any_box,
                any_box_kind=any_box_kind, any_box_score=any_box_score, any_box_xyxy=any_box_xyxy,
                n_post=len(post), n_prey_post=len(prey), n_pre_ge_cut=item['n_pre_ge_cut'],
                max_any=item['max_any'], max_prey=item['max_prey'], truncated=item['truncated'],
                key=truth if k >= 0 else truth, score=float(top[4]) if top is not None else 0.0,
                kind=CLASSES[int(top[5])] if top is not None else '',
                localized=localized, iou=iou_val,
                post=post, pre=item['pre'],
                image=im if (k == 2 and not (top is not None and CLASSES[int(top[5])] == 'sheep' and
                                             top[4] >= CUT and localized)) else None,
            ))
    return rows


def attach_old(rows, old):
    assert len(rows) == len(old), (len(rows), len(old))
    for i, (r, o) in enumerate(zip(rows, old)):
        assert r['seed'] == int(o['seed'])
        if r['k'] >= 0:
            assert o['truth'] == r['truth'] and o['group'] == 'labeled', (i, r['truth'], o)
        elif r['seed'] < 9200:
            assert o['truth'] == 'empty' and o['group'] == 'empty', (i, o)
        else:
            assert o['truth'] == r['band'] and o['group'] == 'hard', (i, o)
        r['old_kind'] = o['kind']
        r['old_score'] = float(o['score'])
        r['old_localized'] = o['localized'] == 'True'
        r['old_strict'] = bool(
            r['k'] >= 0 and o['kind'] == r['truth'] and r['old_localized'] and r['old_score'] >= .45
        )
        r['old_any_top'] = bool(r['k'] >= 0 and r['old_localized'] and r['old_score'] >= .45)
        r['old_fp'] = bool(r['k'] < 0 and r['old_score'] >= .45)
    return rows


def flags_for_sheep(r):
    """Non-exclusive failure flags for a strict sheep miss."""
    top = r['top_xyxy']
    top_score = r['top_score']
    top_kind = r['top_kind']
    top_localized = r['top_localized']
    post = r['post']
    mask_box = r['mask_box']
    flags = {}
    # GT footprint: reconstruct a small proxy mask from the bbox is not valid
    # for irregular sheep masks, so localization flags use the stored mask
    # through any_box_localized/top_localized plus pre-NMS geometry checks
    # added by the caller where a mask is available.
    flags['any_box_localized'] = bool(r['any_box_localized'])
    flags['wrong_species_still_prey'] = bool(
        top_localized and top_score >= CUT and top_kind in KEY_SPECIES and top_kind != 'sheep'
    )
    flags['wrong_top_object'] = bool(
        r['any_box_localized'] and not (top is not None and top_localized and top_score >= CUT)
    )
    flags['position_off'] = bool(
        top is not None and top_score >= CUT and top_kind == 'sheep' and not top_localized
    )
    flags['wrong_species_off_target'] = bool(
        top is not None and top_score >= CUT and top_kind in KEY_SPECIES and top_kind != 'sheep' and not top_localized
    )
    flags['has_prey_box_any_score'] = bool(r['n_prey_post'] > 0)
    flags['low_score'] = bool(r['n_prey_post'] > 0 and top_score < CUT)
    flags['no_candidate'] = bool(r['max_any'] < MINIMUM)
    flags['only_nonprey_post'] = bool(r['n_prey_post'] == 0 and r['n_post'] > 0)
    flags['suppressed_by_nonprey'] = bool(r.get('suppressed_nonprey', False))
    flags['suppressed_by_prey'] = bool(r.get('suppressed_prey', False))
    return flags


def primary_sheep(r, flags, suppressed_nonprey, suppressed_prey):
    if flags['any_box_localized']:
        if r['any_top_localized'] and r['top_kind'] != 'sheep':
            return 'wrong_species_still_prey'
        if not (r['top_xyxy'] is not None and r['top_localized'] and r['top_score'] >= CUT):
            return 'wrong_top_object'
        return 'success'
    if suppressed_nonprey:
        return 'suppressed_by_nonprey'
    if flags['position_off']:
        return 'position_off'
    if flags['wrong_species_off_target']:
        return 'wrong_species_off_target'
    if flags['low_score']:
        return 'low_score'
    if flags['no_candidate']:
        return 'no_candidate'
    if suppressed_prey:
        return 'suppressed_by_prey'
    if flags['only_nonprey_post']:
        return 'only_nonprey_post'
    return 'other_no_localized_prey'


def add_suppression(rows, items):
    """Attach suppression flags using the exact masks (kept out of CSV)."""
    for r, item in zip(rows, items):
        if r['k'] != 2:
            r['suppressed_nonprey'] = False
            r['suppressed_prey'] = False
            continue
        mask = item[1]
        sn = sp = False
        for p in r['pre']:
            if p[7] != 1:
                continue
            b = p[:4]
            if p[4] < CUT or p[5] >= 3:
                continue
            if overlaps(mask, *center(b)):
                if p[9] >= 3:
                    sn = True
                else:
                    sp = True
        r['suppressed_nonprey'] = sn
        r['suppressed_prey'] = sp
    return rows


def table_by_seed(rows):
    out = []
    for seed in TEST:
        sub = [r for r in rows if r['seed'] == seed]
        for specimen in ('cow', 'pig', 'sheep', 'empty', 'hard'):
            part = [r for r in sub if r['key'] == specimen]
            if not part:
                continue
            out.append(dict(
                seed=seed, specimen=specimen, n=len(part),
                old_strict=sum(r['old_strict'] for r in part),
                yolo_strict=sum(r['kind'] == r['truth'] and r['score'] >= CUT and r['localized'] for r in part),
                old_any_top=sum(r['old_any_top'] for r in part),
                yolo_any_top=sum(r['top_localized'] and r['score'] >= CUT for r in part),
                yolo_any_box=sum(r['any_box_localized'] for r in part),
                yolo_typed_iou50=sum(r['kind'] == r['truth'] and r['score'] >= CUT and r['top_iou'] >= .5 for r in part),
                old_fp=sum(r['old_fp'] for r in part),
                yolo_fp=sum(r['k'] < 0 and r['score'] >= CUT for r in part),
            ))
    return out


def table_by_group(rows):
    out = []
    for band in ('near', 'far', 'red_phase', 'moving', 'wall', 'open'):
        for specimen in KEY_SPECIES:
            part = [r for r in rows if r['band'] == band and r['key'] == specimen]
            if not part:
                continue
            out.append(dict(
                band=band, specimen=specimen, n=len(part),
                old_strict=sum(r['old_strict'] for r in part),
                yolo_strict=sum(r['kind'] == r['truth'] and r['score'] >= CUT and r['localized'] for r in part),
                old_any_top=sum(r['old_any_top'] for r in part),
                yolo_any_top=sum(r['top_localized'] and r['score'] >= CUT for r in part),
                yolo_any_box=sum(r['any_box_localized'] for r in part),
                yolo_typed_iou50=sum(r['kind'] == r['truth'] and r['score'] >= CUT and r['top_iou'] >= .5 for r in part),
            ))
        part = [r for r in rows if r['band'] == band and r['k'] < 0]
        if part:
            out.append(dict(
                band=band, specimen='empty', n=len(part),
                old_strict=0, yolo_strict=0, old_any_top=0, yolo_any_top=0, yolo_any_box=0,
                yolo_typed_iou50=0, old_fp=sum(r['old_fp'] for r in part),
                yolo_fp=sum(r['score'] >= CUT for r in part),
            ))
    for band in ('drop', 'level', 'flower', 'birch', 'stone', 'hill'):
        part = [r for r in rows if r['band'] == band and r['k'] < 0]
        if not part:
            continue
        out.append(dict(
            band=band, specimen='hard', n=len(part),
            old_strict=0, yolo_strict=0, old_any_top=0, yolo_any_top=0, yolo_any_box=0,
            yolo_typed_iou50=0, old_fp=sum(r['old_fp'] for r in part),
            yolo_fp=sum(r['score'] >= CUT for r in part),
        ))
    return out


def calibration_sweep(net):
    items = list(local(CAL))
    rows = evaluate_items(net, items, verify_batches=0)
    # drop images to keep memory small
    for r in rows:
        r.pop('image', None)
    sweep = []
    for cut in [round(.20 + .05 * i, 2) for i in range(11)]:
        rec = dict(cut=cut)
        for specimen in KEY_SPECIES:
            part = [r for r in rows if r['k'] >= 0 and r['truth'] == specimen]
            rec[specimen + '_strict'] = sum(r['kind'] == specimen and r['score'] >= cut and r['localized'] for r in part)
            rec[specimen + '_any_top'] = sum(r['top_localized'] and r['score'] >= cut for r in part)
            rec[specimen + '_n'] = len(part)
        for specimen in ('empty', 'hard'):
            part = [r for r in rows if r['key'] == specimen]
            rec[specimen + '_fp'] = sum(r['score'] >= cut for r in part)
            rec[specimen + '_n'] = len(part)
        sweep.append(rec)
    return rows, sweep


def draw_box(draw, origin, scale, b, color, width=1):
    x, y = origin
    draw.rectangle(
        (x + b[0] * scale, y + b[1] * scale, x + b[2] * scale, y + b[3] * scale),
        outline=color, width=width,
    )


def sheet(cases, path, title, cols=6, tile=192):
    if not cases:
        return
    label_h = 34
    rows = (len(cases) + cols - 1) // cols
    out = Image.new('RGB', (cols * tile, rows * (tile + label_h)), '#14202c')
    draw = ImageDraw.Draw(out)
    for j, (im, r, item) in enumerate(cases):
        x, y = (j % cols) * tile, (j // cols) * (tile + label_h)
        out.paste(Image.fromarray(im).resize((tile, tile), Image.NEAREST), (x, y))
        scale = tile / 128
        if r['k'] >= 0:
            draw_box(draw, (x, y), scale, r['mask_box'], '#f2f2f2', 2)
        # post-NMS boxes >= cut; top prey red, other prey yellow, non-prey cyan
        prey_seen = 0
        for b in item['post']:
            if b[4] < CUT:
                continue
            kind = int(b[5])
            if kind < 3:
                color = '#ff4b4b' if prey_seen == 0 else '#ffe04b'
                prey_seen += 1
            else:
                color = '#57e6ff'
            draw_box(draw, (x, y), scale, b[:4], color, 2)
        text = f"{r['seed']} {r['band']} {r['truth']} i={r.get('index', '?')} "
        text += f"{r['top_kind']} {r['top_score']:.2f}"
        draw.text((x + 3, y + tile + 2), text[:40], fill='white')
        draw.text((x + 3, y + tile + 17), f"{r.get('primary', '')} {r.get('flags', '')}"[:44], fill='#ffb86b')
    draw.text((3, 3), title, fill='white')
    out.save(path)


def main():
    started = time.time()
    OUT.mkdir(exist_ok=True)
    net, saved = load_net()
    assert saved['epoch'] == 17 and float(saved['cut']) == CUT and tuple(saved['classes']) == CLASSES
    validation = json.loads(VALIDATION.read_text())

    items = list(local(TEST))
    rows = evaluate_items(net, items, verify_batches=2)
    add_suppression(rows, items)
    old = read_old()
    old_rows_test = old_for_test(old)
    attach_old(rows, old_rows_test)

    # exact reproduction of the published same-batch holdout table
    metric_rows = [
        dict(seed=r['seed'], band=r['band'], key=r['truth'] if r['k'] >= 0 else r['key'],
             score=r['score'], kind=r['kind'], localized=r['localized'], iou=r['top_iou'])
        for r in rows
    ]
    yolo_stats = metrics(metric_rows, CUT)
    old_metric_rows = [
        dict(seed=r['seed'], band=r['band'], key=r['truth'] if r['k'] >= 0 else r['key'],
             score=r['old_score'], kind=r['old_kind'], localized=r['old_localized'])
        for r in rows
    ]
    old_stats = metrics(old_metric_rows, .45)
    assert yolo_stats == validation['yolo'], 'YOLO validation table did not reproduce exactly'
    assert old_stats == validation['old'], 'old validation table did not reproduce exactly'

    # calibration reproduction and sweep (the only place thresholds may be compared)
    cal_rows, sweep = calibration_sweep(net)
    cal_metric = [
        dict(seed=r['seed'], band=r['band'], key=r['truth'] if r['k'] >= 0 else r['key'],
             score=r['score'], kind=r['kind'], localized=r['localized'], iou=r['top_iou'])
        for r in cal_rows
    ]
    cal_stats = metrics(cal_metric, CUT)
    assert cal_stats == validation['calibration'], 'calibration table did not reproduce exactly'
    cal_by_group = []
    for band in ('near', 'far', 'red_phase', 'moving', 'wall', 'open'):
        for specimen in KEY_SPECIES:
            part = [r for r in cal_rows if r['band'] == band and r['k'] >= 0 and r['truth'] == specimen]
            if part:
                cal_by_group.append(dict(
                    band=band, specimen=specimen, n=len(part),
                    strict=sum(r['kind'] == specimen and r['score'] >= CUT and r['localized'] for r in part),
                    any_top=sum(r['top_localized'] and r['score'] >= CUT for r in part),
                    any_box=sum(r['any_box_localized'] for r in part),
                ))
        part = [r for r in cal_rows if r['band'] == band and r['k'] < 0]
        if part:
            cal_by_group.append(dict(
                band=band, specimen='empty', n=len(part), strict=0, any_top=0, any_box=0,
                fp=sum(r['score'] >= CUT for r in part),
            ))
    for band in ('drop', 'level', 'flower', 'birch', 'stone', 'hill'):
        part = [r for r in cal_rows if r['band'] == band and r['k'] < 0]
        if part:
            cal_by_group.append(dict(
                band=band, specimen='hard', n=len(part), strict=0, any_top=0, any_box=0,
                fp=sum(r['score'] >= CUT for r in part),
            ))

    # breakdowns
    by_seed = table_by_seed(rows)
    by_group = table_by_group(rows)

    sheep = [r for r in rows if r['k'] == 2]
    sheep_strict = sum(r['kind'] == 'sheep' and r['score'] >= CUT and r['localized'] for r in sheep)
    sheep_any_top = sum(r['top_localized'] and r['score'] >= CUT for r in sheep)
    sheep_any_box = sum(r['any_box_localized'] for r in sheep)
    assert sheep_strict == validation['yolo']['hits_or_fp']['sheep']
    failures = []
    counts = Counter()
    flag_counts = Counter()
    failure_cases = []
    for r in sheep:
        success = r['kind'] == 'sheep' and r['score'] >= CUT and r['localized']
        if success:
            continue
        flags = flags_for_sheep(r)
        primary = primary_sheep(r, flags, r['suppressed_nonprey'], r['suppressed_prey'])
        counts[primary] += 1
        for name, value in flags.items():
            flag_counts[name] += int(bool(value))
        rec = {k: v for k, v in r.items() if k not in ('post', 'pre', 'image')}
        rec['flags'] = ','.join(k for k, v in flags.items() if v)
        rec['primary'] = primary
        failures.append(rec)
        r['primary'] = primary
        r['flags'] = rec['flags']
        if r['image'] is not None:
            failure_cases.append((r['image'], r, r))

    # background false positives: actual images kept for the sheet
    bg_cases = []
    for r, item in zip(rows, items):
        if r['k'] < 0 and r['score'] >= CUT:
            rr = dict(r)
            rr['primary'] = 'false_positive'
            rr['flags'] = ''
            bg_cases.append((item[0], rr, {'post': r['post'], 'pre': r['pre']}))
    # failure sheet uses the frames that were saved above
    sheet(failure_cases, OUT / 'sheep_failures.png',
          f'Sheep strict failures: {len(failure_cases)} of {len(sheep)} (red=top prey, yellow=other prey, cyan=nonprey, white=GT)', cols=6)
    sheet(bg_cases, OUT / 'background_fp.png',
          f'Background false positives: {len(bg_cases)} (empty/hard); red=top prey, cyan=nonprey', cols=6)

    # full pre/post candidate output for every TEST frame
    with (OUT / 'holdout_candidates.jsonl').open('w') as stream:
        for r in rows:
            meta = {k: v for k, v in r.items() if k not in ('image',)}
            stream.write(json.dumps(meta, sort_keys=True) + '\n')

    def write_csv(path, data, fieldnames=None):
        if not data:
            return
        if fieldnames is None:
            fieldnames = list(dict.fromkeys(k for row in data for k in row))
        with path.open('w', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
            w.writeheader()
            w.writerows(data)

    write_csv(OUT / 'by_seed.csv', by_seed)
    write_csv(OUT / 'by_group.csv', by_group)
    write_csv(OUT / 'sheep_failures.csv', failures)
    write_csv(OUT / 'calibration_sweep.csv', sweep)
    write_csv(OUT / 'calibration_by_group.csv', cal_by_group)
    write_csv(
        OUT / 'species_aggregate.csv',
        [
            dict(species=s,
                 n=sum(r['k'] >= 0 and r['truth'] == s for r in rows),
                 old_strict=sum(r['old_strict'] for r in rows if r['k'] >= 0 and r['truth'] == s),
                 yolo_strict=sum(r['kind'] == s and r['score'] >= CUT and r['localized'] for r in rows
                                 if r['k'] >= 0 and r['truth'] == s),
                 old_any_top=sum(r['old_any_top'] for r in rows if r['k'] >= 0 and r['truth'] == s),
                 yolo_any_top=sum(r['top_localized'] and r['score'] >= CUT for r in rows
                                  if r['k'] >= 0 and r['truth'] == s),
                 yolo_any_box=sum(r['any_box_localized'] for r in rows if r['k'] >= 0 and r['truth'] == s),
                 yolo_typed_iou50=sum(r['kind'] == s and r['score'] >= CUT and r['top_iou'] >= .5 for r in rows
                                      if r['k'] >= 0 and r['truth'] == s))
            for s in KEY_SPECIES
        ],
    )

    result = dict(
        checkpoint=str(CHECKPOINT.relative_to(HUNT.parents[1])),
        sha256=sha256(CHECKPOINT), epoch=int(saved['epoch']), cut=float(saved['cut']),
        classes=list(saved['classes']), seed={'test': list(TEST), 'calibration': list(CAL)},
        threshold_minimum=MINIMUM, old_cut=.45,
        reproduced=dict(old=old_stats == validation['old'], yolo=yolo_stats == validation['yolo'],
                        calibration=cal_stats == validation['calibration']),
        old=old_stats, yolo=yolo_stats, calibration=cal_stats,
        sheep=dict(n=len(sheep), strict=sheep_strict, any_prey_top_localized=sheep_any_top,
                   any_prey_box_localized=sheep_any_box,
                   failures=len(failures), primary=dict(counts), flags=dict(flag_counts)),
        timing_seconds=round(time.time() - started, 1),
    )
    (OUT / 'holdout_verify.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
