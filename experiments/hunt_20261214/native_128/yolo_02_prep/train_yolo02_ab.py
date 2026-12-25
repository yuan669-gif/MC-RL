"""Train YOLO 02 A/B from scratch, single process, serially.

A: six-class head.
B: identical base plus an independent prey/nonprey auxiliary head per scale, lambda=.5.
Same training batches, order, augmentation and common initial weights.
Fixed 40 epochs x 120 steps x batch 16. CAL only for threshold/epoch selection.
TEST is deliberately not loaded or evaluated here.
"""
import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from yolo02_data import TrainSampler, cal_eval
from yolo02_eval import object_target_scores, select_threshold
from yolo02_model import TinyYolo02, TinyYolo02Aux, losses, total_loss

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'yolo_02'
PREFLIGHT = OUT / 'preflight.json'
SEED = 20261217
AUX_SEED = 20261218
EPOCHS, STEPS, BATCH = 40, 120, 16
LR = .002
LAMBDA = .5
MAX_WOLF_FP = 0
MAX_BG_RATE = .01


def guard():
    free = shutil.disk_usage('/mnt/c').free / 2**30
    if free < 7:
        raise RuntimeError(f'C free space too low: {free:.2f} GiB')
    print(f'GUARD C free {free:.2f} GiB', flush=True)


def make_models():
    torch.manual_seed(SEED)
    a = TinyYolo02()
    init = {k: v.detach().clone() for k, v in a.state_dict().items()}
    torch.manual_seed(AUX_SEED)
    b = TinyYolo02Aux()
    missing, unexpected = b.load_state_dict(init, strict=False)
    assert not unexpected
    assert set(missing) == {'aux_small.weight', 'aux_small.bias', 'aux_large.weight', 'aux_large.bias'}
    for k, v in init.items():
        assert torch.equal(v, b.state_dict()[k])
    assert sum(p.numel() for p in a.parameters()) == 237854
    assert sum(p.numel() for p in b.parameters()) == 237960
    return a, b, init


def preflight(sampler, cal):
    guard()
    assert len(cal) == 1876, len(cal)
    n_obj = sum(len(f['objects']) for f in cal)
    n_bg = sum(bool(f['background']) for f in cal)
    assert (n_obj, n_bg) == (1075, 821), (n_obj, n_bg)
    assert set(k for f in cal for b, k in f['objects']) == set(range(6))
    imgs, labels = sampler.batch(1, 1, BATCH, SEED)
    assert imgs.shape == (BATCH, 128, 128, 3) and imgs.dtype == np.uint8
    assert max((k for items in labels for x, y, u, v, k in items), default=-1) < 6
    assert all(0 <= x < u <= 128 and 0 <= y < v <= 128
               for items in labels for x, y, u, v, k in items)
    # Verify the sampler is deterministic and independent of arm.
    again, labels2 = sampler.batch(1, 1, BATCH, SEED)
    assert np.array_equal(imgs, again) and labels == labels2
    a, b, init = make_models()
    t = torch.from_numpy(imgs)
    t0 = time.monotonic()
    a.train(); b.train()
    oa = a(t); ob = b(t)
    la = losses(oa, labels, False); lb = losses(ob, labels, True)
    assert all(torch.isfinite(x).all() for x in la)
    assert all(torch.isfinite(x).all() for x in lb)
    total_loss(lb, True).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())
    assert float(b.aux_small.weight.grad.abs().sum()) > 0
    assert float(b.aux_large.weight.grad.abs().sum()) > 0
    # Exercise CAL scoring without any TEST data.
    t0 = time.monotonic()
    objs, bgs = object_target_scores(a.eval(), cal)
    assert len(objs) == n_obj and len(bgs) == n_bg
    sel = select_threshold(objs, bgs, MAX_WOLF_FP, MAX_BG_RATE)
    eval_seconds = time.monotonic() - t0
    report = dict(
        status='OK', seed=SEED, aux_seed=AUX_SEED,
        epochs=EPOCHS, steps=STEPS, batch=BATCH,
        parameter_counts=dict(A=sum(p.numel() for p in a.parameters()),
                              B=sum(p.numel() for p in b.parameters())),
        common_initial_weights_identical=True, initial_state_sha=__import__('hashlib').sha256(
            b''.join(v.numpy().tobytes() for k, v in sorted(init.items()))).hexdigest(),
        first_batch=dict(images_sha=__import__('hashlib').sha256(imgs.tobytes()).hexdigest(),
                         labels=labels[:2], objects=sum(map(len, labels))),
        cal_frames=len(cal), cal_objects=n_obj, cal_backgrounds=n_bg,
        cal_full_score_seconds=eval_seconds,
        cal_initial_selection=sel,
        constraints=dict(wolf_fp_max=MAX_WOLF_FP, background_fp_rate_max=MAX_BG_RATE),
        test_loaded=False,
        note='CAL-only selection; TEST intentionally not evaluated by this script.',
    )
    OUT.mkdir(exist_ok=True)
    PREFLIGHT.write_text(json.dumps(report, indent=2))
    print('PREFLIGHT_OK', json.dumps({k: report[k] for k in
                                     ('parameter_counts', 'cal_frames', 'cal_objects',
                                      'cal_backgrounds', 'cal_full_score_seconds')},
                                     ensure_ascii=False), flush=True)
    return report


def train_arm(name, net, aux, sampler, cal):
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, LR, total_steps=EPOCHS * STEPS, pct_start=.08, cycle_momentum=False)
    arm_dir = OUT / name
    (arm_dir / 'epochs').mkdir(parents=True, exist_ok=True)
    history = []
    start = time.monotonic()
    print(f'ARM {name} START epoch {EPOCHS} steps {STEPS} batch {BATCH} aux={aux}', flush=True)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        totals = np.zeros(4)
        for step in range(1, STEPS + 1):
            images, labels = sampler.batch(epoch, step, BATCH, SEED)
            opt.zero_grad(set_to_none=True)
            terms = losses(net(torch.from_numpy(images)), labels, aux, LAMBDA)
            loss = total_loss(terms, aux, LAMBDA)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            totals += terms.detach().numpy()
            if step == 1 or step % 20 == 0:
                print('TRAIN %s epoch %02d/%d step %02d/%d obj %.3f box %.3f cls %.3f aux %.3f elapsed %.1fs' %
                      (name, epoch, EPOCHS, step, STEPS, *(totals / step),
                       time.monotonic() - start), flush=True)
        net.eval()
        objs, bgs = object_target_scores(net, cal)
        info = select_threshold(objs, bgs, MAX_WOLF_FP, MAX_BG_RATE)
        info['epoch'] = epoch
        info['loss'] = (totals / STEPS).tolist()
        history.append(info)
        state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        torch.save(dict(state_dict=state, epoch=epoch, classes=('cow', 'pig', 'sheep', 'chicken',
                                                               'wolf', 'other'), arm=name),
                   arm_dir / 'epochs' / f'epoch_{epoch:02d}.pt')
        print('CAL %s epoch %02d cut %.2f %s prey %d/%d wolfFP %d bgFP %d/%d otherFP %d' %
              (name, epoch, info['threshold'], 'FEASIBLE' if info['feasible'] else 'fallback',
               info['prey_tp'], info['prey_n'], info['wolf_fp'], info['bg_fp'], info['bg_n'],
               info['other_fp']), flush=True)
    # Fixed epoch 40 threshold.
    final_info = history[-1]
    torch.save(dict(state_dict=net.state_dict(), epoch=EPOCHS, arm=name, threshold=final_info['threshold'],
                    classes=('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')),
               arm_dir / f'{name}_final.pt')
    # CAL-best: feasibility first, then highest prey recall; ties lower bg, lower wolf, later epoch.
    feasible = [h for h in history if h['feasible']]
    if feasible:
        best_info = max(feasible, key=lambda h: (h['prey_recall'], -h['bg_fp'], -h['wolf_fp'], h['epoch']))
    else:
        best_info = min(history, key=lambda h: (h['wolf_fp'], h['bg_fp'], -h['prey_recall'], h['epoch']))
    best_path = arm_dir / 'epochs' / f"epoch_{best_info['epoch']:02d}.pt"
    best_state = torch.load(best_path, map_location='cpu')['state_dict']
    torch.save(dict(state_dict=best_state, epoch=best_info['epoch'], arm=name,
                    threshold=best_info['threshold'],
                    classes=('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')),
               arm_dir / f'{name}_cal_best.pt')
    history_report = dict(arm=name, aux=aux, selection=dict(
        final=final_info, best=best_info, safety_envelope=dict(
            wolf_fp_max=MAX_WOLF_FP, background_fp_rate_max=MAX_BG_RATE),
        note='hard constraints on CAL only; then max prey recall; tie lower bg/wolf, later epoch; '
             'thresholds use target-score NMS (.05, top64, class-agnostic NMS .45, max16)'),
        history=history)
    (arm_dir / 'history.json').write_text(json.dumps(history_report, indent=2))
    print('ARM %s DONE final cut %.2f best epoch %d cut %.2f' %
          (name, final_info['threshold'], best_info['epoch'], best_info['threshold']), flush=True)
    return history_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    p.add_argument('--train', action='store_true')
    args = p.parse_args()
    if not (args.check or args.train):
        p.error('use --check or --train')
    OUT.mkdir(exist_ok=True)
    if args.train and (OUT / 'A' / 'A_final.pt').exists():
        raise FileExistsError('YOLO 02 A/B training output already exists; preserving it')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    sampler = TrainSampler()
    cal = cal_eval()
    report = preflight(sampler, cal)
    if args.check:
        print('CHECK_ONLY', flush=True)
        return
    # Build both before A training so common weights are exactly the same initial values.
    a, b, init = make_models()
    del init
    gc.collect()
    train_arm('A', a, False, sampler, cal)
    del a
    gc.collect()
    train_arm('B', b, True, sampler, cal)
    (OUT / 'RUN_COMPLETE.json').write_text(json.dumps(dict(
        status='COMPLETE', seeds=dict(model=SEED, aux=AUX_SEED, data=SEED),
        epochs=EPOCHS, steps=STEPS, batch=BATCH, lambda_aux=LAMBDA,
        cal=dict(frames=len(cal), objects=sum(len(f['objects']) for f in cal),
                 backgrounds=sum(bool(f['background']) for f in cal)),
        test_evaluated=False,
    ), indent=2))
    print('TRAIN_COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    main()
