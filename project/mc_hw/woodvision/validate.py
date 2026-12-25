"""Calibration, frozen threshold selection and one-shot test evaluation."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .config import CLASSES, DATA_ROOT, RUN_ROOT, TRAIN_DEFAULTS
from .dataset import WoodDataset, collate, read_jsonl
from .model import TinyWoodYolo, detect as model_detect


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_net(path, device='cpu'):
    ckpt = torch.load(str(path), map_location=device)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    classes = tuple(ckpt.get('classes', CLASSES)) if isinstance(ckpt, dict) else tuple(CLASSES)
    net = TinyWoodYolo(n_classes=len(classes))
    net.load_state_dict(state)
    net.to(device).eval()
    return net, ckpt


def box_iou_np(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=float)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_image(dets, gts, iou_threshold=0.5):
    """Greedy one-to-one matching, dets sorted by score already."""
    used = np.zeros(len(gts), dtype=bool)
    tp = np.zeros(len(dets), dtype=bool)
    for i, det in enumerate(dets):
        if not len(gts):
            continue
        ious = box_iou_np(det[None, :4], gts[:, :4])[0]
        valid = np.where(~used & (ious >= iou_threshold) & (dets[i, 5] == gts[:, 4]))[0]
        if len(valid):
            j = valid[np.argmax(ious[valid])]
            used[j] = True
            tp[i] = True
    return tp, used


def collect_detections(net, rows, root, minimum=0.01, device='cpu', nms_iou=0.45, max_det=20):
    ds = WoodDataset(rows, root=root, split=rows[0]['split'] if rows else 'test', augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate)
    dets = []
    gts = []
    with torch.no_grad():
        for batch in loader:
            images = batch['images'].to(device)
            outputs = model_detect(net, images, minimum=minimum, nms_iou=nms_iou, max_det=max_det)
            for out, target, row in zip(outputs, batch['targets'], batch['rows']):
                out = out.cpu().numpy()
                if len(out):
                    out = out[np.argsort(-out[:, 4])]
                dets.append(out)
                boxes = target['boxes'].cpu().numpy()
                labels = target['labels'].cpu().numpy()
                gts.append(np.concatenate([boxes, labels[:, None]], axis=1) if len(boxes) else np.zeros((0, 5)))
    return dets, gts


def ap50_from_dets(dets, gts):
    total_gt = int(sum(len(g) for g in gts))
    if total_gt == 0:
        return None
    scored = []
    for d, g in zip(dets, gts):
        if len(d):
            tp, _ = match_image(d, g, 0.5)
            for row, hit in zip(d, tp):
                scored.append((float(row[4]), bool(hit)))
    if not scored:
        return 0.0
    scored.sort(key=lambda x: x[0], reverse=True)
    tp_c = np.cumsum([1 if s[1] else 0 for s in scored], dtype=float)
    fp_c = np.cumsum([0 if s[1] else 1 for s in scored], dtype=float)
    recall = tp_c / total_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    # 101-point interpolation (range [0,1], step .01)
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        candidates = precision[recall >= r]
        ap += float(candidates.max()) if len(candidates) else 0.0
    return ap / 101.0


def threshold_metrics(dets, gts, threshold, iou_threshold=0.5):
    tp = fp = fn = 0
    center_errors = []
    empty = empty_fp = 0
    for d, g in zip(dets, gts):
        if len(g) == 0:
            empty += 1
        keep = d[d[:, 4] >= threshold] if len(d) else d
        if len(g) == 0 and len(keep):
            empty_fp += 1
        if len(keep):
            hits, used = match_image(keep, g, iou_threshold)
            ntp = int(hits.sum())
            tp += ntp
            fp += int(len(keep) - ntp)
            fn += int(len(g) - ntp)
            if ntp:
                for det, hit in zip(keep, hits):
                    if hit:
                        # closest matched gt center (matching was greedy)
                        ious = box_iou_np(det[None, :4], g[:, :4])[0]
                        j = int(np.argmax(ious))
                        c1 = (det[:2] + det[2:4]) / 2.0
                        c2 = (g[j, :2] + g[j, 2:4]) / 2.0
                        center_errors.append(float(np.linalg.norm(c1 - c2)))
        else:
            fn += int(len(g))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return dict(threshold=float(threshold), precision=precision, recall=recall,
                tp=int(tp), fp=int(fp), fn=int(fn),
                background_images=int(empty), background_fp_images=int(empty_fp),
                background_fp_rate=(empty_fp / empty) if empty else None,
                center_error_median=float(np.median(center_errors)) if center_errors else None,
                center_error_mean=float(np.mean(center_errors)) if center_errors else None)


def scan_thresholds(dets, gts, start=0.10, stop=0.90, step=0.05):
    rows = []
    n = int(round((stop - start) / step)) + 1
    for i in range(n):
        t = round(start + i * step, 2)
        rows.append(threshold_metrics(dets, gts, t))
    return rows


def choose_threshold(rows, max_background_fp=0.05):
    valid = [r for r in rows if r['background_fp_rate'] is not None and
             r['background_fp_rate'] <= max_background_fp + 1e-12]
    if not valid:
        return None, 'no threshold met background FP constraint'
    # Highest recall, then lower background FP, then higher precision, then higher threshold.
    best = max(valid, key=lambda r: (r['recall'], -r['background_fp_rate'], r['precision'], r['threshold']))
    return best, 'ok'


def per_map_metrics(dets, gts, rows, threshold):
    out = []
    seeds = [int(r['seed']) for r in rows]
    for seed in sorted(set(seeds)):
        idx = [i for i, s in enumerate(seeds) if s == seed]
        m = threshold_metrics([dets[i] for i in idx], [gts[i] for i in idx], threshold)
        m['seed'] = seed
        m['n_images'] = len(idx)
        m['n_gt'] = int(sum(len(gts[i]) for i in idx))
        out.append(m)
    return out


def latency_ms(net, sample_image, n=60, device='cpu', threshold=0.35):
    x = torch.from_numpy(np.asarray(sample_image, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(5):
            model_detect(net, x, minimum=threshold)
        times = []
        for _ in range(int(n)):
            t0 = time.perf_counter()
            model_detect(net, x, minimum=threshold)
            times.append((time.perf_counter() - t0) * 1000.0)
    return dict(p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)))


def top_failure_rows(rows, dets, gts, threshold, limit=12):
    """Return images with the largest localization misses / false positives."""
    scored = []
    for row, d, g in zip(rows, dets, gts):
        keep = d[d[:, 4] >= threshold] if len(d) else d
        hits, used = match_image(keep, g, 0.5) if len(keep) else (np.zeros(0, dtype=bool), np.zeros(len(g), dtype=bool))
        fn = int(len(g) - int(used.sum()))
        fp = int(len(keep) - int(hits.sum()))
        scored.append((fn + 5 * fp, fn, fp, row['id']))
    scored.sort(reverse=True)
    return scored[:limit]


def write_per_map_csv(rows, path):
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--split', choices=('cal', 'test'), required=True)
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--data', type=Path, default=DATA_ROOT)
    args = ap.parse_args()
    run_dir = args.run
    # Keep the loader's data path explicit even when the run lives elsewhere.
    rows = read_jsonl(Path(args.data) / 'annotations.jsonl')
    rows = [r for r in rows if r['split'] == args.split]
    best, ckpt = load_net(run_dir / 'best.pt')
    dets, gts = collect_detections(best, rows, args.data, minimum=0.01)
    if args.split == 'cal':
        if args.freeze:
            target = run_dir / 'frozen.json'
            if target.exists() and not args.force:
                raise SystemExit(f'{target} already exists; refuse to overwrite a frozen threshold')
            scan = scan_thresholds(dets, gts)
            chosen, status = choose_threshold(scan)
            if chosen is None:
                raise SystemExit(status)
            payload = dict(weights=str(run_dir / 'best.pt'), weights_sha256=sha256_file(run_dir / 'best.pt'),
                           checkpoint_sha256=sha256_file(run_dir / 'best.pt'), threshold=chosen['threshold'],
                           selection='highest recall with empty-frame FP <= 5%',
                           selected=chosen, scan=scan, ap50=ap50_from_dets(dets, gts),
                           classes=list(ckpt.get('classes', CLASSES)), data=str(args.data),
                           per_map=per_map_metrics(dets, gts, rows, chosen['threshold']),
                           config=json.loads((run_dir / 'config.json').read_text()))
            if rows:
                sample = np.asarray(Image.open(Path(args.data) / rows[0]['image']).convert('RGB'))
                payload['latency'] = latency_ms(best, sample, threshold=chosen['threshold'])
            target.write_text(json.dumps(payload, indent=2))
            write_per_map_csv(payload['per_map'], run_dir / 'cal_per_map.csv')
            print(json.dumps(payload, indent=2))
        else:
            ap50 = ap50_from_dets(dets, gts)
            scan = scan_thresholds(dets, gts)
            chosen, status = choose_threshold(scan)
            print(json.dumps(dict(split='cal', ap50=ap50, chosen=chosen, status=status, scan=scan), indent=2))
    else:
        if not args.frozen:
            raise SystemExit('test requires --frozen')
        frozen = run_dir / 'frozen.json'
        if not frozen.exists():
            raise SystemExit('missing frozen.json; run validate --split cal --freeze first')
        f = json.loads(frozen.read_text())
        threshold = float(f['threshold'])
        m = threshold_metrics(dets, gts, threshold)
        m.update(ap50=ap50_from_dets(dets, gts), split='test', n_images=len(rows),
                 n_gt=int(sum(len(g) for g in gts)),
                 per_map=per_map_metrics(dets, gts, rows, threshold), frozen_threshold=threshold,
                 frozen_weights_sha256=f.get('weights_sha256'),
                 timestamp=time.strftime('%Y-%m-%d %H:%M:%S'))
        if rows:
            sample = np.asarray(Image.open(Path(args.data) / rows[0]['image']).convert('RGB'))
            m['latency'] = latency_ms(best, sample, threshold=threshold)
        target = run_dir / 'test_metrics.json'
        if target.exists() and not args.force:
            raise SystemExit(f'{target} already exists; test is one-shot once frozen')
        target.write_text(json.dumps(m, indent=2))
        write_per_map_csv(m['per_map'], run_dir / 'per_map.csv')
        print(json.dumps(m, indent=2))


if __name__ == '__main__':
    main()
