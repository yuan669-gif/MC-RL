"""Frozen-threshold TEST evaluation for YOLO 02 A/B.

Reads FROZEN_SELECTION.json (thresholds/epochs selected only on CAL) and evaluates
exactly those checkpoints on the held-out test split. No post-test selection.
"""
import csv
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from yolo02_data import CLASSES, PREY, test_eval_detailed
from yolo02_model import TinyYolo02, TinyYolo02Aux, candidate_batch

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / 'yolo_02'
OUT = MODEL / 'test_eval'
CLASSES = tuple(CLASSES)


def iou_xyxy(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-9)


def roc_auc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(ss):
        j = i
        while j < len(ss) and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = (i + j + 1) / 2.0
        i = j
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def avg_precision(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    npos = int(y.sum())
    if npos == 0:
        return None
    order = np.argsort(-s, kind='mergesort')
    ss = s[order]; yy = y[order]
    ap = 0.0; last_rec = 0.0; i = 0
    while i < len(ss):
        j = i
        while j < len(ss) and ss[j] == ss[i]:
            j += 1
        sel = yy[:j]
        tp = int(sel.sum())
        precision = tp / j
        recall = tp / npos
        ap += (recall - last_rec) * precision
        last_rec = recall
        i = j
    return float(ap)


def median_or_none(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def summarize(objects, backgrounds):
    n = len(objects)
    n_prey = sum(o['cls'] in PREY for o in objects)
    n_wolf = sum(o['cls'] == 4 for o in objects)
    n_other = sum(o['cls'] == 5 for o in objects)
    loc_center = sum(o['loc_center_hit'] for o in objects)
    loc_iou = sum(o['loc_iou50'] for o in objects)
    localized = [o for o in objects if o['loc_iou50']]
    correct_localized = sum(o['cls_correct'] for o in localized)
    # confusion conditioned on IoU50 localization
    conf = [[0] * 6 for _ in range(6)]
    pred_count = Counter()
    true_localized = Counter()
    correct_by_class = Counter()
    for o in localized:
        conf[o['cls']][o['pred_class']] += 1
        pred_count[o['pred_class']] += 1
        true_localized[o['cls']] += 1
        correct_by_class[o['cls']] += int(o['cls_correct'])
    per_class = {}
    for k, name in enumerate(CLASSES):
        sup = true_localized[k]
        cor = correct_by_class[k]
        pred = pred_count[k]
        precision = cor / pred if pred else 0.0
        recall = cor / sup if sup else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = dict(localized_support=sup, correct=cor, predictions=pred,
                               precision=precision, recall=recall, f1=f1,
                               gt_total=sum(o['cls'] == k for o in objects))
    macro_f1 = float(np.mean([v['f1'] for v in per_class.values()]))
    # Target recall / false release at the frozen threshold is added by caller because
    # threshold is per object row already: target_pass is computed there.
    prey_pass = sum(o['cls'] in PREY and o['target_pass'] for o in objects)
    prey_by_class = {}
    for k, name in enumerate(CLASSES[:4]):
        sel = [o for o in objects if o['cls'] == k]
        prey_by_class[name] = dict(n=len(sel), tp=sum(o['target_pass'] for o in sel),
                                   recall=sum(o['target_pass'] for o in sel) / len(sel) if sel else None)
    wolf_pass = sum(o['cls'] == 4 and o['target_pass'] for o in objects)
    other_pass = sum(o['cls'] == 5 and o['target_pass'] for o in objects)
    ys = [o['cls'] in PREY for o in objects]
    scores = [o['target_score'] for o in objects]
    ys_w = [o['cls'] in PREY for o in objects if o['cls'] != 5]
    scores_w = [o['target_score'] for o in objects if o['cls'] != 5]
    ys_o = [o['cls'] in PREY for o in objects if o['cls'] != 4]
    scores_o = [o['target_score'] for o in objects if o['cls'] != 4]
    bg_n = len(backgrounds)
    bg_fp = sum(b['bg_fp'] for b in backgrounds)
    bg_score_max = [b['bg_score'] for b in backgrounds]
    return dict(
        objects=n, prey=n_prey, wolf=n_wolf, other=n_other,
        localization=dict(center_hit=loc_center, center_hit_rate=loc_center / n if n else None,
                          iou50=loc_iou, iou50_rate=loc_iou / n if n else None,
                          median_center_error=median_or_none([o['center_error'] for o in objects]),
                          per_class={name: dict(n=sum(o['cls'] == k for o in objects),
                                                center_hit=sum(o['loc_center_hit'] for o in objects if o['cls'] == k),
                                                iou50=sum(o['loc_iou50'] for o in objects if o['cls'] == k))
                                     for k, name in enumerate(CLASSES)}),
        classification=dict(localized=len(localized),
                            top1=correct_localized / len(localized) if localized else None,
                            top1_correct=correct_localized, macro_f1=macro_f1,
                            per_class=per_class, confusion=conf),
        target=dict(threshold=None, prey_tp=prey_pass, prey_n=n_prey,
                    prey_recall=prey_pass / n_prey if n_prey else None,
                    prey_by_class=prey_by_class, wolf_fp=wolf_pass,
                    wolf_n=n_wolf, wolf_fp_rate=wolf_pass / n_wolf if n_wolf else None,
                    other_fp=other_pass, other_n=n_other, other_fp_rate=other_pass / n_other if n_other else None,
                    background_frames=bg_n, background_fp=bg_fp,
                    background_fp_rate=bg_fp / bg_n if bg_n else None,
                    background_max_score_mean=float(np.mean(bg_score_max)) if bg_score_max else None,
                    auroc_prey_vs_all=roc_auc(ys, scores),
                    ap_prey_vs_all=avg_precision(ys, scores),
                    auroc_prey_vs_wolf=roc_auc(ys_w, scores_w),
                    ap_prey_vs_wolf=avg_precision(ys_w, scores_w),
                    auroc_prey_vs_other=roc_auc(ys_o, scores_o),
                    ap_prey_vs_other=avg_precision(ys_o, scores_o),
                    preys=prey_by_class),
    )


def group_by(rows, keyfunc):
    out = defaultdict(list)
    for r in rows:
        out[keyfunc(r)].append(r)
    return out


def write_csv(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def eval_config(model, thresh, frames):
    objects, backgrounds = [], []
    for start in range(0, len(frames), 16):
        chunk = frames[start:start + 16]
        images = np.stack([f['image'] for f in chunk])
        t = torch.from_numpy(images)
        obj_cands = candidate_batch(model, t, mode='objectness', min_score=.05)
        tgt_cands = candidate_batch(model, t, mode='target', min_score=.05)
        for fidx, (f, oc, tc) in enumerate(zip(chunk, obj_cands, tgt_cands)):
            oc = oc.cpu().numpy(); tc = tc.cpu().numpy()
            oc_boxes = oc[:, :4] if len(oc) else np.zeros((0, 4))
            oc_probs = oc[:, 6:12] if len(oc) else np.zeros((0, 6))
            tc_boxes = tc[:, :4] if len(tc) else np.zeros((0, 4))
            tc_scores = tc[:, 5] if len(tc) else np.zeros(0)
            for j, (box, k) in enumerate(f['objects']):
                gt = np.asarray(box, float)
                x1, y1, x2, y2 = map(float, box)
                ious = np.array([iou_xyxy(gt, b) for b in oc_boxes]) if len(oc_boxes) else np.zeros(0)
                bi = int(np.argmax(ious)) if len(ious) else -1
                best_iou = float(ious[bi]) if len(ious) else 0.0
                centers = (oc_boxes[:, :2] + oc_boxes[:, 2:4]) / 2 if len(oc_boxes) else np.zeros((0, 2))
                center_hit = bool(len(centers) and ((centers[:, 0] >= x1) & (centers[:, 0] <= x2) &
                                                    (centers[:, 1] >= y1) & (centers[:, 1] <= y2)).any())
                pred_class = int(np.argmax(oc_probs[bi])) if bi >= 0 else -1
                if bi >= 0:
                    c = (oc_boxes[bi, :2] + oc_boxes[bi, 2:4]) / 2
                    center_error = float(np.hypot(c[0] - (x1 + x2) / 2, c[1] - (y1 + y2) / 2))
                else:
                    center_error = None
                tc_center = (tc_boxes[:, :2] + tc_boxes[:, 2:4]) / 2 if len(tc_boxes) else np.zeros((0, 2))
                inside = ((tc_center[:, 0] >= x1) & (tc_center[:, 0] <= x2) &
                          (tc_center[:, 1] >= y1) & (tc_center[:, 1] <= y2)) if len(tc_center) else np.zeros(0, bool)
                target_score = float(tc_scores[inside].max()) if inside.any() else 0.0
                objects.append(dict(
                    frame=fidx, map=f['map'], sequence=f['sequence'], source=f['source'],
                    group=f['group'], scene=f.get('scene'), cls=int(k), cls_name=CLASSES[int(k)],
                    loc_center_hit=center_hit, loc_iou50=bool(best_iou >= .5),
                    best_iou=best_iou, center_error=center_error, pred_class=pred_class,
                    cls_correct=bool(pred_class == int(k)) if best_iou >= .5 else False,
                    target_score=target_score, target_pass=bool(target_score >= thresh),
                    is_prey=bool(int(k) in PREY), is_wolf=bool(int(k) == 4), is_other=bool(int(k) == 5),
                    black_sheep=bool(f['group'] in ('black_sheep', 'black_sheep_hit')),
                ))
            if f['background']:
                bg_score = float(tc_scores.max()) if len(tc_scores) else 0.0
                backgrounds.append(dict(
                    frame=fidx, map=f['map'], sequence=f['sequence'], source=f['source'],
                    group=f['group'], scene=f.get('scene'), bg_score=bg_score,
                    bg_fp=bool(bg_score >= thresh),
                ))
    summary = summarize(objects, backgrounds)
    summary['target']['threshold'] = thresh
    # per map and background/condition summaries
    by_map = {}
    obj_maps = group_by(objects, lambda r: r['map'])
    bg_maps = group_by(backgrounds, lambda r: r['map'])
    for m in sorted(set(obj_maps) | set(bg_maps)):
        by_map[m] = summarize(obj_maps.get(m, []), bg_maps.get(m, []))
        by_map[m]['target']['threshold'] = thresh
    by_group = {}
    obj_groups = group_by(objects, lambda r: r['group'])
    bg_groups = group_by(backgrounds, lambda r: r['group'])
    for g in sorted(set(obj_groups) | set(bg_groups)):
        by_group[g] = summarize(obj_groups.get(g, []), bg_groups.get(g, []))
        by_group[g]['target']['threshold'] = thresh
    bg_by_group = {}
    for g, rs in bg_groups.items():
        bg_by_group[g] = dict(frames=len(rs), fp=sum(r['bg_fp'] for r in rs),
                              rate=sum(r['bg_fp'] for r in rs) / len(rs) if rs else None)
    # local sequence summaries (public heldout images are independent, not temporal sequences)
    seq_obj = group_by(objects, lambda r: (r['map'], r['sequence']))
    seq_bg = group_by(backgrounds, lambda r: (r['map'], r['sequence']))
    seq_rows = []
    frame_count = Counter((f['map'], f['sequence']) for f in frames)
    for key in sorted(set(seq_obj) | set(seq_bg)):
        rs = seq_obj.get(key, [])
        bs = seq_bg.get(key, [])
        s = summarize(rs, bs)
        s['target']['threshold'] = thresh
        seq_rows.append(dict(map=key[0], sequence=key[1], frames=frame_count[key],
                             background_frames=len(bs),
                             objects=len(rs), prey=sum(r['is_prey'] for r in rs),
                             wolf=sum(r['is_wolf'] for r in rs), other=sum(r['is_other'] for r in rs),
                             loc_center_hit=s['localization']['center_hit_rate'],
                             loc_iou50=s['localization']['iou50_rate'],
                             cls_top1=s['classification']['top1'],
                             prey_recall=s['target']['prey_recall'],
                             wolf_fp=s['target']['wolf_fp'], other_fp=s['target']['other_fp'],
                             bg_fp=s['target']['background_fp']))
    return dict(summary=summary, by_map=by_map, by_group=by_group,
                background_by_group=bg_by_group, per_sequence=seq_rows,
                object_rows=objects, background_rows=backgrounds)


def main():
    OUT.mkdir(exist_ok=True)
    frozen = json.loads((MODEL / 'FROZEN_SELECTION.json').read_text())
    frames = test_eval_detailed()
    data_counts = dict(frames=len(frames), objects=sum(len(f['objects']) for f in frames),
                       backgrounds=sum(bool(f['background']) for f in frames),
                       maps=dict(Counter(f['map'] for f in frames)),
                       objects_by_class=dict(Counter(CLASSES[k] for f in frames for b, k in f['objects'])),
                       sources=dict(Counter(f['source'] for f in frames)))
    results = dict(frozen=frozen, data_counts=data_counts, configs={})
    all_object_rows = []
    all_background_rows = []
    per_map_rows = []
    per_sequence_rows = []
    per_condition_rows = []
    bg_group_rows = []
    for name, cfg in frozen['configs'].items():
        print('EVAL', name, 'epoch', cfg['epoch'], 'threshold', cfg['threshold'], flush=True)
        model = TinyYolo02Aux() if cfg['arm'] == 'B' else TinyYolo02()
        ckpt = torch.load(MODEL / cfg['arm'] / (f"{cfg['arm']}_final.pt" if cfg['kind'] == 'final'
                                               else f"{cfg['arm']}_cal_best.pt"), map_location='cpu')
        model.load_state_dict(ckpt['state_dict']); model.eval()
        res = eval_config(model, cfg['threshold'], frames)
        results['configs'][name] = dict(epoch=cfg['epoch'], threshold=cfg['threshold'],
                                        summary=res['summary'], by_map=res['by_map'],
                                        by_group=res['by_group'],
                                        background_by_group=res['background_by_group'])
        for r in res['object_rows']:
            all_object_rows.append(dict(config=name, arm=cfg['arm'], kind=cfg['kind'],
                                        threshold=cfg['threshold'], **r))
        for r in res['background_rows']:
            all_background_rows.append(dict(config=name, arm=cfg['arm'], kind=cfg['kind'],
                                            threshold=cfg['threshold'], **r))
        for m, s in res['by_map'].items():
            per_map_rows.append(dict(config=name, arm=cfg['arm'], kind=cfg['kind'],
                                     map=m, threshold=cfg['threshold'],
                                     **{k: v for k, v in s.items() if k in ('objects', 'prey', 'wolf', 'other')},
                                     loc_center_hit=s['localization']['center_hit_rate'],
                                     loc_iou50=s['localization']['iou50_rate'],
                                     cls_top1=s['classification']['top1'],
                                     prey_recall=s['target']['prey_recall'],
                                     wolf_fp=s['target']['wolf_fp'], other_fp=s['target']['other_fp'],
                                     background_frames=s['target']['background_frames'],
                                     background_fp=s['target']['background_fp'],
                                     background_fp_rate=s['target']['background_fp_rate']))
        for g, s in res['by_group'].items():
            per_condition_rows.append(dict(config=name, group=g, objects=s['objects'],
                                           loc_center_hit=s['localization']['center_hit_rate'],
                                           loc_iou50=s['localization']['iou50_rate'],
                                           cls_top1=s['classification']['top1'],
                                           prey_recall=s['target']['prey_recall'],
                                           wolf_fp=s['target']['wolf_fp'],
                                           background_frames=s['target']['background_frames'],
                                           background_fp=s['target']['background_fp']))
        for g, s in res['background_by_group'].items():
            bg_group_rows.append(dict(config=name, group=g, **s))
        for r in res['per_sequence']:
            per_sequence_rows.append(dict(config=name, arm=cfg['arm'], kind=cfg['kind'], **r))
        del model, res, ckpt
        gc.collect()
    # write wide CSVs
    object_fields = ['config', 'arm', 'kind', 'threshold', 'frame', 'map', 'sequence', 'source',
                     'group', 'scene', 'cls', 'cls_name', 'loc_center_hit', 'loc_iou50', 'best_iou',
                     'center_error', 'pred_class', 'cls_correct', 'target_score', 'target_pass',
                     'is_prey', 'is_wolf', 'is_other', 'black_sheep']
    write_csv(OUT / 'objects.csv', all_object_rows, object_fields)
    bg_fields = ['config', 'arm', 'kind', 'threshold', 'frame', 'map', 'sequence', 'source',
                 'group', 'scene', 'bg_score', 'bg_fp']
    write_csv(OUT / 'backgrounds.csv', all_background_rows, bg_fields)
    map_fields = ['config', 'arm', 'kind', 'map', 'threshold', 'objects', 'prey', 'wolf', 'other',
                  'loc_center_hit', 'loc_iou50', 'cls_top1', 'prey_recall', 'wolf_fp', 'other_fp',
                  'background_frames', 'background_fp', 'background_fp_rate']
    write_csv(OUT / 'per_map.csv', per_map_rows, map_fields)
    seq_fields = ['config', 'arm', 'kind', 'map', 'sequence', 'frames', 'background_frames',
                  'objects', 'prey', 'wolf', 'other', 'loc_center_hit', 'loc_iou50', 'cls_top1',
                  'prey_recall', 'wolf_fp', 'other_fp', 'bg_fp']
    write_csv(OUT / 'per_sequence.csv', per_sequence_rows, seq_fields)
    cond_fields = ['config', 'group', 'objects', 'loc_center_hit', 'loc_iou50', 'cls_top1',
                   'prey_recall', 'wolf_fp', 'background_frames', 'background_fp']
    write_csv(OUT / 'per_condition.csv', per_condition_rows, cond_fields)
    write_csv(OUT / 'background_by_group.csv', bg_group_rows,
              ['config', 'group', 'frames', 'fp', 'rate'])
    (OUT / 'test_results.json').write_text(json.dumps(results, indent=2))
    # data-count audit
    assert data_counts['frames'] == 2221, data_counts
    assert data_counts['objects'] == 1313, data_counts
    assert data_counts['backgrounds'] == 922, data_counts
    assert not frozen['used_test_for_selection']
    print('TEST_EVAL_COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    main()
