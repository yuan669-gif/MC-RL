"""Launch at most two independent teacher-data collectors under one map-test wrapper.

The normal Windows run_map_test.py guard is intentionally one-job.  The user asked for
two simultaneous Minecraft games; this parent runs one guard at the wrapper level and
then launches two isolated child processes, each with its own Xvfb display, seed, output
directory and JVM.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--parallel', type=int, choices=(1, 2), default=2)
    ap.add_argument('--ticks', type=int, default=24000)
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit('duplicate seeds')
    out = HERE / args.batch
    out.mkdir(parents=True, exist_ok=True)
    pending = list(args.seeds)
    jobs = {}
    errors = []
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', LP_NUM_THREADS='2',
               _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 '
                             '-XX:MaxHeapFreeRatio=30')
    try:
        while pending or jobs:
            for seed, proc in list(jobs.items()):
                if proc.poll() is None:
                    continue
                jobs.pop(seed)
                if proc.returncode:
                    errors.append(seed)
                    print('FAILED', seed, proc.returncode, flush=True)
                else:
                    print('CLOSED', seed, flush=True)
            while pending and len(jobs) < args.parallel:
                seed = pending.pop(0)
                print('START', seed, flush=True)
                log = open(out / f'{seed}.log', 'xb')
                proc = subprocess.Popen(
                    ['xvfb-run', '-a', sys.executable, '-B', '-u',
                     str(HERE / 'collect_expert_bc.py'),
                     '--batch', args.batch, '--seed', str(seed),
                     '--ticks', str(args.ticks)],
                    stdout=log, stderr=subprocess.STDOUT, env=env)
                jobs[seed] = proc
            if jobs:
                import time
                time.sleep(2)
    finally:
        for proc in jobs.values():
            proc.wait()
    if errors:
        raise SystemExit(f'collector failures: {errors}')


if __name__ == '__main__':
    main()
