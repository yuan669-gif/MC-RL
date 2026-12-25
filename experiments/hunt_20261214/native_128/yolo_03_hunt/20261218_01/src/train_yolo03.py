"""Fine-tune YOLO 03 from frozen B_final on new water/hard data.

Only one new detector is trained.  The frozen crop classifier and all survival
controller rules remain untouched.  CAL only selects the epoch; TEST is never
loaded here.
"""
import argparse
import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(RUN / 'src'))

from yolo02_model import TinyYolo02Aux, losses, total_loss  # noqa: E402
from yolo02_eval import object_target_scores, select_threshold  # noqa: E402
from yolo02_data import cal_eval  # noqa: E402
from yolo03_data import Yolo03Sampler  # noqa: E402
from yolo03_eval import eval_frames, new_eval_frames  # noqa: E402

WEIGHT = N / 'yolo_02' / 'B' / 'B_final.pt'
WEIGHT_SHA = '42b4aad1eb1f78442c70a8f15a1fcf35ea2731aa11b89bec068529699e581830'
OUT = RUN / 'weights'
LOG = RUN / 'train.log'
SEED = 20261218
EPOCHS, STEPS, BATCH = 12, 120, 16
LR = .0003
LAMBDA = .5
MAX_WOLF_FP = 0
MAX_BG_RATE = .01


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load_baseline():
    assert sha256(WEIGHT) == WEIGHT_SHA, 'B_final hash changed'
    state = torch.load(WEIGHT, map_location='cpu')
    state = state['state_dict'] if isinstance(state, dict) and 'state_dict' in state else state
    net = TinyYolo02Aux()
    missing, unexpected = net.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    return net, state


def save(path, net, opt, sched, epoch, info, config, kind):
    payload = dict(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                   optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                   epoch=epoch, classes=('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other'),
                   arm='YOLO03', kind=kind, aux_lambda=LAMBDA, selection=info, config=config,
                   rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                            python=random.getstate()))
    torch.save(payload, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if (OUT / 'last.pt').exists() or (RUN / 'train_history.jsonl').exists():
        raise SystemExit('training outputs already exist; refusing to overwrite')
    OUT.mkdir(exist_ok=True)
    log_handle = LOG.open('w', encoding='utf-8')
    sys.stdout = Tee(sys.stdout, log_handle)
    sampler = Yolo03Sampler()
    # CAL target score is a fast surrogate for epoch selection; controller-level
    # water/filter calibration is run after training and before TEST.
    cal = eval_frames('cal', old=True, new=True)
    print('DATA_READY new_cal', len(new_eval_frames('cal')), 'total_cal', len(cal), flush=True)
    pre = dict(
        weight_sha256=sha256(WEIGHT), new_cal_frames=len(new_eval_frames('cal')),
        old_cal_frames=len(cal_eval()), total_cal_frames=len(cal),
        sampler_batch=sampler.composition(0, 0, args.batch, SEED),
        epochs=args.epochs, steps=args.steps, batch=args.batch, lr=LR, aux_lambda=LAMBDA,
        seed=SEED, parameter_count=int(sum(x.numel() for x in TinyYolo02Aux().parameters())),
        test_loaded=False,
    )
    # Shape/loss/gradient preflight on the real sampler; no TEST.
    seed_all(SEED)
    net, init_state = load_baseline()
    init_sha = hashlib.sha256(b''.join(v.numpy().tobytes() for k, v in sorted(init_state.items()))).hexdigest()
    images, labels = sampler.batch(1, 1, args.batch, SEED)
    for items in labels:
        for x, y, u, v, k in items:
            assert 0 <= x < u <= 128 and 0 <= y < v <= 128 and 0 <= k < 6
    t = torch.from_numpy(images)
    net.train()
    terms = losses(net(t), labels, True, LAMBDA)
    loss = total_loss(terms, True, LAMBDA)
    assert torch.isfinite(terms).all() and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert float(terms[0]) >= 0
    pre.update(first_batch_labels=labels[:2], first_batch_objects=sum(map(len, labels)),
               loss_components=[float(x) for x in terms], initial_state_sha=init_sha,
               grads_finite=True)
    (RUN / 'preflight_train.json').write_text(json.dumps(pre, indent=2))
    print('PREFLIGHT_OK', json.dumps({k: pre[k] for k in ('sampler_batch', 'parameter_count',
                                                         'first_batch_objects', 'loss_components')}),
          flush=True)
    if args.check:
        return
    seed_all(SEED)
    net, _ = load_baseline()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.0005)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=args.epochs * args.steps,
                                                pct_start=.08, cycle_momentum=False)
    config = dict(weight=dict(path=str(WEIGHT), sha256=WEIGHT_SHA), epochs=args.epochs,
                  steps=args.steps, batch=args.batch, lr=LR, weight_decay=.0005,
                  optimizer='AdamW', scheduler='OneCycle', pct_start=.08,
                  grad_clip=10.0, threads=args.threads, seed=SEED, aux_lambda=LAMBDA,
                  classes=('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other'),
                  model='TinyYolo02Aux', test_loaded=False)
    (RUN / 'config.json').write_text(json.dumps(config, indent=2))
    history = []
    best = None
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        totals = np.zeros(4)
        t0 = time.monotonic()
        for step in range(1, args.steps + 1):
            images, labels = sampler.batch(epoch, step, args.batch, SEED)
            opt.zero_grad(set_to_none=True)
            terms = losses(net(torch.from_numpy(images)), labels, True, LAMBDA)
            loss = total_loss(terms, True, LAMBDA)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            totals += terms.detach().numpy()
            if step == 1 or step % 20 == 0:
                print('TRAIN epoch %02d/%d step %03d/%d obj %.3f box %.3f cls %.3f aux %.3f '
                      'lr %.2e elapsed %.1fs' % (epoch, args.epochs, step, args.steps,
                                                  *(totals / step), opt.param_groups[0]['lr'],
                                                  time.monotonic() - start), flush=True)
        net.eval()
        objs, bgs = object_target_scores(net, cal)
        selected = select_threshold(objs, bgs, MAX_WOLF_FP, MAX_BG_RATE)
        selected['epoch'] = epoch
        selected['train_seconds'] = time.monotonic() - t0
        info = dict(epoch=epoch, selected=selected, train_loss=(totals / args.steps).tolist(),
                    elapsed=time.monotonic() - start)
        history.append(info)
        with (RUN / 'train_history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(info) + '\n')
        save(OUT / 'last.pt', net, opt, sched, epoch, info, config, 'last')
        rank = (selected.get('prey_recall', 0.0), -selected.get('bg_fp', 999999),
                -selected.get('wolf_fp', 999999), epoch)
        if best is None or rank > best[0]:
            best = (rank, epoch, selected)
            save(OUT / 'best.pt', net, opt, sched, epoch, info, config, 'cal_best')
        print('CAL epoch %02d threshold %.2f prey %d/%d wolfFP %d bgFP %d/%d otherFP %d' %
              (epoch, selected['threshold'], selected['prey_tp'], selected['prey_n'],
               selected['wolf_fp'], selected['bg_fp'], selected['bg_n'], selected['other_fp']),
              flush=True)
    torch.save(dict(selected=best[2], epoch=best[1], history=history, config=config,
                    data=dict(manifest=RUN / 'manifest.csv',
                              manifest_sha256=sha256(RUN / 'manifest.csv'))),
               RUN / 'selected.json')
    (RUN / 'TRAIN_COMPLETE.json').write_text(json.dumps(dict(
        complete=True, best_epoch=best[1], selected=best[2], epochs=args.epochs,
        steps=args.steps, batch=args.batch, images=args.epochs * args.steps * args.batch,
        best_sha256=sha256(OUT / 'best.pt'), last_sha256=sha256(OUT / 'last.pt')),
        indent=2))
    print('TRAIN_COMPLETE', json.dumps(dict(best_epoch=best[1], selected=best[2])), flush=True)


if __name__ == '__main__':
    main()
