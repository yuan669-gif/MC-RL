"""Train the tiny log-wh detector.  No game and no network are used."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CLASSES, DATA_ROOT, IMAGE_SIZE, TRAIN_DEFAULTS
from .dataset import WoodDataset, collate, read_jsonl
from .loss import yolo_loss
from .model import TinyWoodYolo
from .validate import (ap50_from_dets, collect_detections, sha256_file, threshold_metrics)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(rows, data_root, split, augment, batch, limit=None, overfit=False):
    ds = WoodDataset(rows, root=data_root, split=split, augment=augment, limit=limit)
    if overfit:
        # fixed verified training images, no augmentation and no random sampling
        loader = DataLoader(ds, batch_size=min(batch, len(ds)), shuffle=False, num_workers=0,
                            collate_fn=collate)
    else:
        loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, collate_fn=collate)
    return ds, loader


def eval_cal(net, cal_rows, data_root, threshold=0.10):
    dets, gts = collect_detections(net, cal_rows, data_root, minimum=0.01)
    m = threshold_metrics(dets, gts, threshold)
    m['ap50'] = ap50_from_dets(dets, gts)
    return m, dets, gts


def save_ckpt(path, net, classes, config, epoch, threshold=None):
    payload = dict(state_dict=net.state_dict(), classes=list(classes), epoch=int(epoch),
                   config=config, model='tiny_wood_yolo_v1', input='128x128 RGB normalized x/127.5-1',
                   box='log-wh')
    if threshold is not None:
        payload['threshold'] = float(threshold)
    torch.save(payload, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA_ROOT)
    p.add_argument('--annotations', type=Path)
    p.add_argument('--run', type=Path, default=Path('runs/woodvision/wood_v1'))
    p.add_argument('--epochs', type=int, default=TRAIN_DEFAULTS['epochs'])
    p.add_argument('--steps', type=int, default=TRAIN_DEFAULTS['steps'])
    p.add_argument('--batch', type=int, default=TRAIN_DEFAULTS['batch'])
    p.add_argument('--seed', type=int, default=TRAIN_DEFAULTS['seed'])
    p.add_argument('--lr', type=float, default=TRAIN_DEFAULTS['lr'])
    p.add_argument('--overfit', type=int, default=0)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(max(1, args.threads))
    run_dir = args.run
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} already has files; refusing to overwrite weights or history')
    ann = args.annotations or (args.data / 'annotations.jsonl')
    rows = read_jsonl(ann)
    train = [r for r in rows if r['split'] == 'train']
    cal = [r for r in rows if r['split'] == 'cal']
    if not train:
        raise SystemExit('no training rows')
    if args.overfit:
        # one clear-object rich fixed sample from the training split
        pos = [r for r in train if r.get('objects')]
        pos.sort(key=lambda r: (-len(r['objects']), r['id']))
        train = pos[:args.overfit]
        cal = []  # no calibration claim in the fit-only diagnostic
        augment = False
        epochs = 1
        steps = args.steps
        batch = min(args.batch, max(1, len(train)))
    else:
        augment = True
        epochs = args.epochs
        steps = args.steps
        batch = args.batch
    if not train:
        raise SystemExit('no selected training rows')
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / 'train.log'
    handle = log_path.open('a', encoding='utf-8')
    old_stdout = sys.stdout
    sys.stdout = Tee(old_stdout, handle)
    try:
        seed_everything(args.seed)
        torch.manual_seed(args.seed)
        train_ds, train_loader = make_loader(train, args.data, 'train', augment, batch,
                                             limit=None, overfit=bool(args.overfit))
        if len(train_loader) == 0:
            raise SystemExit('empty train loader')
        cal_ds = WoodDataset(cal, root=args.data, split='cal', augment=False) if cal else None
        net = TinyWoodYolo(n_classes=len(CLASSES))
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=TRAIN_DEFAULTS['weight_decay'])
        total_steps = max(1, epochs * steps)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                    pct_start=0.08, div_factor=25.0, final_div_factor=1000.0,
                                                    cycle_momentum=False)
        config = dict(seed=args.seed, epochs=epochs, steps_per_epoch=steps, batch=batch,
                      overfit=int(args.overfit), lr=args.lr,
                      weight_decay=TRAIN_DEFAULTS['weight_decay'], optimizer='AdamW',
                      scheduler='OneCycle', pct_start=0.08, grad_clip=10.0, threads=args.threads,
                      classes=list(CLASSES), image_size=IMAGE_SIZE, normalization='x/127.5-1',
                      model='tiny_wood_yolo_v1', data=str(args.data), annotations=str(ann),
                      annotations_sha256=sha256_file(ann), train_rows=len(train), cal_rows=len(cal),
                      augment=augment, min_object_score=TRAIN_DEFAULTS['min_object_score'],
                      nms_iou=TRAIN_DEFAULTS['nms_iou'], max_det=TRAIN_DEFAULTS['max_det'])
        (run_dir / 'config.json').write_text(json.dumps(config, indent=2))
        print('TRAIN_START', json.dumps(config), flush=True)
        history = []
        best_key = None
        metrics_path = run_dir / 'metrics.jsonl'
        train_iter = None
        for epoch in range(1, epochs + 1):
            t0 = time.monotonic()
            net.train()
            sums = dict(total=0.0, obj=0.0, box=0.0, cls=0.0)
            positive = 0
            train_iter = iter(train_loader)
            for step in range(1, steps + 1):
                while True:
                    try:
                        batch_data = next(train_iter)
                        break
                    except StopIteration:
                        train_iter = iter(train_loader)
                images = batch_data['images']
                loss = yolo_loss(net(images), batch_data['targets'])
                opt.zero_grad(set_to_none=True)
                loss['total'].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                sched.step()
                for k in sums:
                    sums[k] += float(loss[k])
                positive += int(loss['positive'])
                if step % 10 == 0 or step == steps:
                    print(f'TRAIN epoch {epoch:02d}/{epochs} step {step:03d}/{steps} '
                          f'total {float(loss["total"]):.4f} obj {float(loss["obj"]):.4f} '
                          f'box {float(loss["box"]):.4f} cls {float(loss["cls"]):.4f} '
                          f'lr {opt.param_groups[0]["lr"]:.2e} pos {positive}', flush=True)
            train_metrics = {k: v / max(1, steps) for k, v in sums.items()}
            cal_metrics = None
            if cal_ds is not None and len(cal):
                net.eval()
                cal_metrics, _, _ = eval_cal(net, cal, args.data, threshold=TRAIN_DEFAULTS['min_object_score'])
                cal_metrics['epoch'] = epoch
            row = dict(epoch=epoch, train=train_metrics, cal=cal_metrics, seconds=time.monotonic() - t0,
                       lr=opt.param_groups[0]['lr'])
            history.append(row)
            with metrics_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            if cal_metrics is not None:
                key = (cal_metrics.get('ap50') if cal_metrics.get('ap50') is not None else -1.0,
                       -(cal_metrics.get('background_fp_rate') if cal_metrics.get('background_fp_rate') is not None else 1.0))
                if best_key is None or key > best_key:
                    best_key = key
                    save_ckpt(run_dir / 'best.pt', net, CLASSES, config, epoch,
                              threshold=TRAIN_DEFAULTS['min_object_score'])
            save_ckpt(run_dir / 'last.pt', net, CLASSES, config, epoch,
                      threshold=TRAIN_DEFAULTS['min_object_score'])
            print('EPOCH_DONE', json.dumps(row), flush=True)
        if args.overfit:
            net.eval()
            dets, gts = collect_detections(net, train, args.data, minimum=0.01)
            m = threshold_metrics(dets, gts, 0.10)
            m['ap50'] = ap50_from_dets(dets, gts)
            m['overfit_rows'] = len(train)
            (run_dir / 'overfit_metrics.json').write_text(json.dumps(m, indent=2))
            print('OVERFIT_DONE', json.dumps(m), flush=True)
        print('TRAIN_COMPLETE', run_dir, 'best_key', best_key, flush=True)
    finally:
        sys.stdout = old_stdout
        handle.close()


if __name__ == '__main__':
    main()
