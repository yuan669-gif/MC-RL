"""Offline replay of YOLO 01 on fourth/fifth-round course trajectories.

Reads the already saved RGB observations and trace.jsonl only.  It does not
start the game, change the controller, or train anything.
"""
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    CHECKPOINT, CLASSES, CUT, NATIVE, center, hashlib, infer_details,
    load_net, sha256,
)

OUT = HERE
RUNS = ('04', '05')
ROUND5_LABELS = HERE / 'round5_attempt_labels.json'
ROUND4_LABELS = NATIVE / 'decision_review' / 'attempts.csv'

# Cited review segments from the handoff and the fifth-round report.
KEY_TICKS = {
    ('05', '83'): [480, 484, 488, 492, 496, 500, 504, 508, 512, 516, 520, 524,
                   528, 532, 536, 540, 544, 548, 552, 556, 560, 564, 568, 572,
                   576, 580, 584, 588, 592, 596, 600, 604, 608, 612, 616],
    ('05', '607'): [580, 588, 592, 596, 600, 604, 608, 612, 616, 620],
    ('05', '211'): [88, 128, 196, 200, 204, 220, 236, 252, 268, 284, 300, 304,
                    732, 736, 740, 744, 748],
    ('04', '401'): [604, 620, 628, 632, 636, 644, 652, 660, 840, 844, 860, 864, 868,
                    876, 884, 892, 900, 908, 916],
    ('04', '47'): [904, 912, 920, 928, 936, 940, 944, 952, 960, 968, 976, 980,
                   988, 996, 1004],
    ('04', '307'): [396, 400, 404, 408, 456, 460, 464, 500, 504, 508, 512,
                    520, 532, 672, 680, 688, 696, 704, 712, 720, 724, 856, 864,
                    872, 880],
    ('05', '307'): [380, 388, 396, 404, 412, 420, 424, 428, 432, 436, 440, 444,
                    448, 452, 456, 460],
    ('05', '11'): list(range(820, 976, 4)),
}
SELECT_WINDOWS = {
    ('05', '83'): range(460, 620, 4),
    ('05', '607'): range(564, 624, 4),
    ('05', '211'): list(range(56, 312, 4)) + list(range(724, 760, 4)),
    ('04', '401'): list(range(620, 660, 4)) + list(range(820, 920, 4)),
    ('04', '47'): range(900, 1010, 4),
    ('04', '307'): list(range(396, 460, 4)) + list(range(500, 520, 4))
    + list(range(672, 728, 4)) + list(range(848, 880, 4)),
    ('05', '307'): range(380, 460, 4),
    ('05', '11'): range(780, 980, 4),
}
COURSE_SEEDS = {
    '04': [11, 23, 47, 83, 149, 211, 307, 401, 503, 607],
    '05': [11, 23, 47, 83, 149, 211, 307, 401, 503, 607],
}


def load_round4_labels():
    labels = {}
    with ROUND4_LABELS.open() as stream:
        for r in csv.DictReader(stream):
            if r['run'] == '4':
                labels[(r['seed'], int(r['tick']))] = r['review']
    return labels


def load_round5_labels():
    if not ROUND5_LABELS.exists():
        return {}
    return {(str(r['seed']), int(r['tick'])): r['review']
            for r in json.loads(ROUND5_LABELS.read_text())}


def load_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frame_record(run, seed, tick, row, item):
    post = item['post']
    prey = [b for b in post if int(b[5]) < 3]
    nonprey = [b for b in post if int(b[5]) >= 3]
    top = prey[0] if prey else None
    top_any = post[0] if post else None
    top_nonprey = max(nonprey, key=lambda b: b[4]) if nonprey else None
    prey_cut = [b for b in prey if b[4] >= CUT]
    top_center = center(top[:4]) if top is not None else None
    nearest = None
    if prey_cut:
        nearest = min(prey_cut, key=lambda b: np.hypot(center(b[:4])[0] - 64, center(b[:4])[1] - 64))
    nearest_center = center(nearest[:4]) if nearest is not None else None
    return dict(
        run=run, seed=str(seed), tick=int(tick), action=row['action'],
        old_seen=row.get('seen'), old_pred=row.get('predicted'),
        old_score=row.get('raw_score'), old_confirmed=row.get('confirmed'),
        old_ready=row.get('ready'), old_life=row.get('life'),
        old_flash_gain=row.get('flash_gain'), old_native_xy=row.get('native_xy'),
        old_target=row.get('target'), old_xyz=row.get('xyz'),
        yolo_top_kind=CLASSES[int(top[5])] if top is not None else '',
        yolo_top_score=float(top[4]) if top is not None else 0.0,
        yolo_top_box=[float(v) for v in top[:4]] if top is not None else None,
        yolo_top_center=list(top_center) if top_center is not None else None,
        yolo_top_dist_center=(float(np.hypot(top_center[0] - 64, top_center[1] - 64))
                              if top_center is not None else None),
        yolo_top_contains_center=bool(top is not None and top[0] <= 64 <= top[2]
                                      and top[1] <= 64 <= top[3]),
        yolo_n_prey_ge_cut=len(prey_cut),
        yolo_prey_boxes_ge_cut=[[CLASSES[int(b[5])], float(b[4])] + [float(v) for v in b[:4]]
                                for b in prey_cut],
        yolo_nearest_prey_kind=CLASSES[int(nearest[5])] if nearest is not None else '',
        yolo_nearest_prey_score=float(nearest[4]) if nearest is not None else 0.0,
        yolo_nearest_prey_center=list(nearest_center) if nearest_center is not None else None,
        yolo_nearest_prey_dist_center=(float(np.hypot(nearest_center[0] - 64, nearest_center[1] - 64))
                                       if nearest_center is not None else None),
        yolo_nearest_prey_contains_center=bool(nearest is not None and nearest[0] <= 64 <= nearest[2]
                                               and nearest[1] <= 64 <= nearest[3]),
        yolo_top_any_kind=CLASSES[int(top_any[5])] if top_any is not None else '',
        yolo_top_any_score=float(top_any[4]) if top_any is not None else 0.0,
        yolo_top_nonprey_kind=CLASSES[int(top_nonprey[5])] if top_nonprey is not None else '',
        yolo_top_nonprey_score=float(top_nonprey[4]) if top_nonprey is not None else 0.0,
        yolo_post_count=len(post), yolo_pre_count=len(item['pre']),
        yolo_max_any=float(item['max_any']), yolo_max_prey=float(item['max_prey']),
        **{'post': post, 'pre': item['pre']},
    )


def write_course_rows(records, path):
    fields = list(records[0].keys())
    fields = [f for f in fields if f not in ('post', 'pre')]
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in records:
            flat = dict(r)
            for k in ('old_native_xy', 'old_target', 'old_xyz', 'yolo_top_box',
                      'yolo_top_center', 'yolo_prey_boxes_ge_cut', 'yolo_nearest_prey_center'):
                if flat.get(k) is not None and not isinstance(flat[k], str):
                    flat[k] = json.dumps(flat[k])
            writer.writerow(flat)


def draw_frame(im, rec, row, title, tile=192, truth=''):
    pic = Image.fromarray(im).resize((tile, tile), Image.NEAREST)
    draw = ImageDraw.Draw(pic)
    scale = tile / 128
    # center crosshair
    cx, cy = 64 * scale, 64 * scale
    draw.line((cx - 5, cy, cx + 5, cy), fill='white', width=1)
    draw.line((cx, cy - 5, cx, cy + 5), fill='white', width=1)
    prey_seen = 0
    for b in rec['post']:
        if b[4] < .15:
            continue
        kind = int(b[5])
        if kind < 3:
            if prey_seen == 0:
                color = '#ff4b4b' if b[4] >= CUT else '#ff9a45'
            else:
                color = '#ffe04b' if b[4] >= CUT else '#d8c95a'
            prey_seen += 1
        else:
            color = '#57e6ff'
        draw.rectangle((b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale),
                       outline=color, width=2)
        if b[4] >= .15 and (kind < 3 and b[4] >= .25 or kind >= 3 and b[4] >= CUT):
            draw.text((b[0] * scale + 1, b[1] * scale + 1), f'{b[4]:.2f}', fill=color)
    y = tile
    draw.rectangle((0, y, tile, y + 34), fill='#101820')
    draw.text((2, y + 2), title[:48], fill='white')
    top = f"{rec['yolo_top_kind'] or '-'} {rec['yolo_top_score']:.2f} " \
          f"old={rec['old_pred'] if rec['old_pred'] is not None else '-'} " \
          f"{rec['old_score']:.2f}" if rec['old_score'] is not None else \
          f"{rec['yolo_top_kind'] or '-'} {rec['yolo_top_score']:.2f}"
    if truth:
        top = f'truth={truth} ' + top
    draw.text((2, y + 17), top[:48], fill='#ffbd6b')
    return pic


def sheet(items, path, cols=6, tile=192, title=''):
    """items: list of (im, rec, row, label, truth)."""
    if not items:
        return
    label_h = 36
    rows_n = (len(items) + cols - 1) // cols
    out = Image.new('RGB', (cols * tile, rows_n * (tile + label_h)), '#14202c')
    draw = ImageDraw.Draw(out)
    for j, (im, rec, row, label, truth) in enumerate(items):
        x, y = (j % cols) * tile, (j // cols) * (tile + label_h)
        pic = draw_frame(im, rec, row, label, tile=tile, truth=truth)
        out.paste(pic, (x, y))
    if title:
        draw.text((3, 3), title, fill='white')
    out.save(path)


def main():
    started = time.time()
    OUT.mkdir(exist_ok=True)
    net, saved = load_net()
    assert saved['epoch'] == 17 and float(saved['cut']) == CUT
    labels4 = load_round4_labels()
    labels5 = load_round5_labels()

    all_records = []
    attempt_rows = []
    attempt_images = {'04': [], '05': []}
    neighbour_rows = []
    selected = []
    summary = []
    for run in RUNS:
        round_root = NATIVE / f'course_hunt_{run}'
        for seed in COURSE_SEEDS[run]:
            path = round_root / str(seed)
            rows = load_trace(path / 'trace.jsonl')
            with np.load(path / 'frames.npz') as z:
                frames = z['frames']
                ticks = [int(t) for t in z['ticks']]
            assert len(rows) == len(frames), (run, seed, len(rows), len(frames))
            assert ticks == [int(r['tick']) for r in rows] or ticks == [4 * i for i in range(len(rows))]
            records = []
            for start in range(0, len(frames), 16):
                chunk = frames[start:start + 16]
                import torch
                details = infer_details(net, torch.from_numpy(chunk))
                for j, item in enumerate(details):
                    i = start + j
                    records.append(frame_record(run, seed, ticks[i], rows[i], item))
            all_records.extend(records)
            tick_to_index = {r['tick']: i for i, r in enumerate(records)}
            # per-attempt summary and neighbours
            for i, (row, rec) in enumerate(zip(rows, records)):
                if row['action'] != 'attempt':
                    continue
                truth = labels4.get((str(seed), rec['tick'])) if run == '04' else labels5.get((str(seed), rec['tick']))
                if truth is None:
                    truth = ''
                old_xy = row.get('native_xy')
                dist_old = None
                if rec['yolo_top_center'] is not None and old_xy is not None:
                    dist_old = float(np.hypot(rec['yolo_top_center'][0] - old_xy[0],
                                              rec['yolo_top_center'][1] - old_xy[1]))
                attempt_rows.append(dict(
                    run=run, seed=seed, tick=rec['tick'], truth=truth,
                    action=row['action'], old_pred=row.get('predicted'), old_score=row.get('raw_score'),
                    old_ready=row.get('ready'), old_confirmed=row.get('confirmed'),
                    old_native_xy=json.dumps(old_xy) if old_xy is not None else '',
                    old_verifier=row.get('verifier'),
                    yolo_top_kind=rec['yolo_top_kind'], yolo_top_score=rec['yolo_top_score'],
                    yolo_top_box=json.dumps(rec['yolo_top_box']),
                    yolo_top_center=json.dumps(rec['yolo_top_center']),
                    yolo_top_dist_center=rec['yolo_top_dist_center'],
                    yolo_top_contains_center=rec['yolo_top_contains_center'],
                    yolo_top_dist_old=dist_old,
                    yolo_n_prey_ge_cut=rec['yolo_n_prey_ge_cut'],
                    yolo_nearest_prey_kind=rec['yolo_nearest_prey_kind'],
                    yolo_nearest_prey_score=rec['yolo_nearest_prey_score'],
                    yolo_nearest_prey_center=json.dumps(rec['yolo_nearest_prey_center']),
                    yolo_nearest_prey_dist_center=rec['yolo_nearest_prey_dist_center'],
                    yolo_nearest_prey_contains_center=rec['yolo_nearest_prey_contains_center'],
                    yolo_top_any_kind=rec['yolo_top_any_kind'],
                    yolo_top_any_score=rec['yolo_top_any_score'],
                    yolo_top_nonprey_kind=rec['yolo_top_nonprey_kind'],
                    yolo_top_nonprey_score=rec['yolo_top_nonprey_score'],
                    yolo_prey_ge_cut=bool(rec['yolo_n_prey_ge_cut'] > 0),
                    life=rec['old_life'],
                ))
                attempt_images[run].append((frames[i], rec, row, f'R{run} {seed} t={rec["tick"]}', truth))
                for off in range(-2, 3):
                    j = i + off
                    if j < 0 or j >= len(records):
                        neighbour_rows.append(dict(run=run, seed=seed, attempt_tick=rec['tick'],
                                                  offset=off, tick='', exists=False, truth=truth))
                        continue
                    rj, oj = records[j], rows[j]
                    neighbour_rows.append(dict(
                        run=run, seed=seed, attempt_tick=rec['tick'], offset=off,
                        tick=rj['tick'], exists=True, truth=truth, action=oj['action'],
                        old_seen=oj.get('seen'), old_pred=oj.get('predicted'),
                        old_score=oj.get('raw_score'), old_ready=oj.get('ready'),
                        old_confirmed=oj.get('confirmed'),
                        old_verifier=oj.get('verifier'),
                        yolo_top_kind=rj['yolo_top_kind'], yolo_top_score=rj['yolo_top_score'],
                        yolo_top_dist_center=rj['yolo_top_dist_center'],
                        yolo_top_contains_center=rj['yolo_top_contains_center'],
                        yolo_prey_ge_cut=bool(rj['yolo_n_prey_ge_cut'] > 0),
                        yolo_top_any_kind=rj['yolo_top_any_kind'],
                        yolo_top_any_score=rj['yolo_top_any_score'],
                    ))
            # selected candidate output: attempts +/- 2 and cited windows
            chosen = set()
            for i, row in enumerate(rows):
                if row['action'] == 'attempt':
                    chosen.update(range(max(0, i - 2), min(len(rows), i + 3)))
            key = (run, str(seed))
            chosen.update(tick_to_index[t] for t in SELECT_WINDOWS.get(key, ()) if t in tick_to_index)
            chosen.update(tick_to_index[t] for t in KEY_TICKS.get(key, ()) if t in tick_to_index)
            for i in sorted(chosen):
                selected.append(dict(
                    run=run, seed=seed, tick=records[i]['tick'],
                    row={k: rows[i].get(k) for k in ('action', 'seen', 'predicted', 'raw_score',
                                                    'ready', 'confirmed', 'native_xy', 'life',
                                                    'flash_gain', 'target', 'verifier', 'xyz')},
                    yolo=records[i],
                ))
            # per-seed summary
            summary.append(dict(
                run=run, seed=seed, decisions=len(records),
                attempts=sum(r['action'] == 'attempt' for r in rows),
                old_seen=sum(bool(r.get('seen')) for r in rows),
                yolo_prey_ge_cut=sum(r['yolo_n_prey_ge_cut'] > 0 for r in records),
                yolo_prey_near_center=sum(r['yolo_nearest_prey_contains_center'] for r in records),
                yolo_pig_top=sum(r['yolo_top_kind'] == 'pig' for r in records),
                yolo_cow_top=sum(r['yolo_top_kind'] == 'cow' for r in records),
                yolo_sheep_top=sum(r['yolo_top_kind'] == 'sheep' for r in records),
                yolo_top_scores=[r['yolo_top_score'] for r in records if r['yolo_top_kind']],
            ))
            # key sheet
            ticks_needed = KEY_TICKS.get(key, [])
            if ticks_needed:
                items = []
                for t in ticks_needed:
                    if t not in tick_to_index:
                        continue
                    i = tick_to_index[t]
                    items.append((frames[i], records[i], rows[i], f'R{run} {seed} t={t}', ''))
                sheet(items, OUT / f'key_{run}_{seed}.png', cols=6, tile=192,
                      title=f'R{run} seed {seed}: key frames, red/yellow prey, orange below cut, cyan nonprey')
            # per-seed attempt-neighbour sheet
            attempts = [(i, r) for i, r in enumerate(rows) if r['action'] == 'attempt']
            if attempts:
                cols = 5
                tile = 160
                label_h = 36
                out = Image.new('RGB', (cols * tile, len(attempts) * (tile + label_h)), '#14202c')
                for row_i, (i, row) in enumerate(attempts):
                    for c, off in enumerate(range(-2, 3)):
                        j = i + off
                        if j < 0 or j >= len(rows):
                            continue
                        label = f'off={off:+d} t={records[j]["tick"]}'
                        pic = draw_frame(frames[j], records[j], rows[j], label, tile=tile)
                        out.paste(pic, (c * tile, row_i * (tile + label_h)))
                out.save(OUT / f'sequences_{run}_{seed}.png')
            print('DONE', run, seed, len(records), flush=True)

    write_course_rows(all_records, OUT / 'course_frames_04_05.csv')

    # attempts table
    attempt_fields = list(attempt_rows[0])
    with (OUT / 'course_attempts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=attempt_fields)
        writer.writeheader()
        writer.writerows(attempt_rows)
        # extra human-friendly summary
    by_attempt = defaultdict(dict)
    for n in neighbour_rows:
        if not n['exists']:
            continue
        by_attempt[(n['run'], n['seed'], n['attempt_tick'])][n['offset']] = n
    with (OUT / 'course_attempt_neighbors.csv').open('w', newline='') as stream:
        fields = ['run', 'seed', 'attempt_tick', 'truth']
        for off in range(-2, 3):
            fields += [f'off{off:+d}_{k}' for k in ('tick', 'action', 'old_seen', 'old_pred',
                                                     'old_score', 'yolo_top_kind', 'yolo_top_score',
                                                     'yolo_prey_ge_cut', 'yolo_top_dist_center')]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for a in attempt_rows:
            key = (a['run'], str(a['seed']), a['tick'])
            rec = dict(run=a['run'], seed=a['seed'], attempt_tick=a['tick'], truth=a['truth'])
            for off in range(-2, 3):
                n = by_attempt[key].get(off)
                if n is None:
                    continue
                for k in ('tick', 'action', 'old_seen', 'old_pred', 'old_score',
                          'yolo_top_kind', 'yolo_top_score', 'yolo_prey_ge_cut', 'yolo_top_dist_center'):
                    rec[f'off{off:+d}_{k}'] = n[k]
            writer.writerow(rec)

    # attempt sheets
    sheet(attempt_images['04'], OUT / 'attempts_04.png', cols=6, tile=192,
          title='Fourth-round attempt frames (truth from reviewed attempts.csv)')
    sheet(attempt_images['05'], OUT / 'attempts_05.png', cols=6, tile=192,
          title='Fifth-round attempt frames (truth labels: round5_attempt_labels.json when present)')

    # selected pre/post candidates
    with (OUT / 'course_selected_candidates.jsonl').open('w') as stream:
        for rec in selected:
            stream.write(json.dumps(rec, sort_keys=True) + '\n')

    # summary
    for s in summary:
        scores = s.pop('yolo_top_scores')
        s['yolo_top_prey_median'] = round(float(np.median(scores)), 3) if scores else 0
    with (OUT / 'course_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    meta = dict(
        checkpoint=str(CHECKPOINT.relative_to(NATIVE.parents[1])), sha256=sha256(CHECKPOINT),
        epoch=int(saved['epoch']), cut=float(saved['cut']), runs=list(RUNS),
        seeds=COURSE_SEEDS, cutoff_for_drawing=CUT, pre_nms_minimum=.05,
        key_ticks={f'{k[0]}/{k[1]}': v for k, v in KEY_TICKS.items()},
        select_windows={f'{k[0]}/{k[1]}': list(v) for k, v in SELECT_WINDOWS.items()},
        timing_seconds=round(time.time() - started, 1),
    )
    (OUT / 'course_replay.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE', OUT, 'records', len(all_records), 'attempts', len(attempt_rows),
          'seconds', meta['timing_seconds'], flush=True)


if __name__ == '__main__':
    main()
