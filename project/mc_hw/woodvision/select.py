"""Deterministic per-seed curation of the collected positive and negative scans.

The plan asks for 25-35% empty trunks and equal map coverage.  We collect more
frames than the budget, then retain a fixed, non-performance-based subset:
35 positive + 15 tree-free frames for each map (50 per map).
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from .config import DATA_ROOT, SPLIT_SEEDS
from .dataset import read_jsonl


def evenly(items, k):
    if k >= len(items):
        return list(items)
    if k <= 1:
        return [items[len(items) // 2]]
    idx = [round(i * (len(items) - 1) / (k - 1)) for i in range(k)]
    return [items[i] for i in idx]


def choose(rows, positive=35, negative=15):
    chosen = []
    for seed in sorted(set(int(r['seed']) for r in rows)):
        srows = sorted([r for r in rows if int(r['seed']) == seed], key=lambda r: (r['tick'], r['id']))
        pos = [r for r in srows if r.get('objects')]
        neg = [r for r in srows if not r.get('objects')]
        pick_pos = evenly(pos, positive)
        pick_neg = evenly(neg, negative)
        # If one class is short, fill from the other but record the actual ratio.
        if len(pick_pos) < positive:
            extra = [r for r in neg if r not in pick_neg]
            pick_neg += extra[:positive - len(pick_pos)]
        if len(pick_neg) < negative:
            extra = [r for r in pos if r not in pick_pos]
            pick_pos += extra[:negative - len(pick_neg)]
        chosen.extend(pick_pos + pick_neg)
    chosen.sort(key=lambda r: (r['split'], r['seed'], r['tick'], r['id']))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DATA_ROOT)
    ap.add_argument('--source', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--positive', type=int, default=35)
    ap.add_argument('--negative', type=int, default=15)
    ap.add_argument('--move-unused', action='store_true')
    args = ap.parse_args()
    data = args.data
    source = args.source or (data / 'annotations_all.jsonl')
    out = args.out or (data / 'annotations.jsonl')
    rows = read_jsonl(source)
    chosen = choose(rows, args.positive, args.negative)
    (out.parent).mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    selected = {r['id'] for r in chosen}
    moved = 0
    if args.move_unused:
        for r in rows:
            if r['id'] in selected:
                continue
            src = data / r['image']
            if not src.is_file():
                continue
            dst = data / 'unused_images' / r['split'] / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            shutil.move(str(src), str(dst))
            moved += 1
    by_split = defaultdict(lambda: dict(images=0, positive=0, negative=0))
    for r in chosen:
        d = by_split[r['split']]
        d['images'] += 1
        d['positive' if r.get('objects') else 'negative'] += 1
    summary = dict(source=str(source), out=str(out), per_map_positive=args.positive,
                   per_map_negative=args.negative, selected=len(chosen),
                   moved_unused=moved, splits=dict(by_split))
    (out.parent / 'selection.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
