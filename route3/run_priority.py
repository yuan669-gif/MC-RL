"""Full natural-spawn games for the three-log policy via Windows run_map_test.py."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

from test_sprint import HERE, ROOT, guard, read, report, signature


def files():
    result = signature()
    for path in (HERE/'explore_first.py', HERE/'run_priority.py'):
        result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def play(out, seed, config):
    import numpy as np
    from explore_first import priority_controller
    Day = priority_controller()
    from joint_day import run, make_env
    from joint_night import torch
    if files() != config['files'] or seed not in config['seeds']:
        raise RuntimeError('Unexpected code revision or map')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    class Game(Day):
        def summary(self, t, s):
            return dict(super().summary(t,s), revision=config['revision'], fixture='natural',
                        stop_mode='full', official=False)

    run(seed, Game, out, make_env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--job', type=int)
    args = parser.parse_args()
    if not args.batch.startswith('priority') or not args.batch.isalnum():
        parser.error('Use a fresh batch name such as priority01')
    out = HERE/args.batch
    if args.job is not None:
        return play(out, args.job, read(out/'config.json'))
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error('Provide unique seeds')
    guard()
    out.mkdir(exist_ok=False)
    manifest = files()
    config = dict(pose='natural', stop='full', seeds=args.seeds, files=manifest,
                  revision=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    (out/'config.json').write_text(json.dumps(config, indent=2))
    for seed in args.seeds:
        guard()
        print('START', seed, flush=True)
        with (out/f'{seed}.log').open('xb') as f:
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,
                            '--batch',args.batch,'--job',str(seed)], check=True,
                           stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                    LP_NUM_THREADS='2',MKL_NUM_THREADS='1',
                                    _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC'))
        guard()
        print('CLOSED',seed,flush=True)
        report(out,args.seeds)
    from review_sprint import review
    review(out)


if __name__ == '__main__':
    main()
