"""Serial, natural-spawn Minecraft diagnostics. Run under the WSL course env."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from run_wood_navigation import ROOT, BASE, CODE, WEIGHTS, guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('seeds', type=int, nargs='+')
    parser.add_argument('--ticks', type=int, default=24000)
    parser.add_argument('--stop-at-tools', action='store_true')
    parser.add_argument('--require-tools', action='store_true', help='End diagnostic at 6000 if tools are missing')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.ticks <= 24000 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Choose unique seeds and 1 to 24000 ticks')
    if args.worker:
        sys.argv.extend(['--code-dir', str(CODE)])
        from day_chain import run_day
        from benchmark_wood import torch
        from survive_day.survive_specs import require_java8
        torch.set_num_threads(1)
        require_java8()
        seed = args.seeds[0]
        return run_day(seed, args.ticks, args.out / str(seed), WEIGHTS, args.stop_at_tools, args.require_tools)

    files = json.loads((BASE/'manifest.json').read_text())['files']
    for name in ('benchmark_wood.py', 'wood_single_controller.py', 'wood_shore_escape.py',
                 'wood_foliage.py', 'wood_exploration.py', 'day_chain.py',
                 'run_wood_navigation.py', Path(__file__).name):
        files[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(files=files, seeds=args.seeds, budget=args.ticks, training=False,
                    action_repeat=1, standard_observations=True, natural=True,
                    stop_at_tools=args.stop_at_tools, require_tools=args.require_tools,
                    wood='argmax', survival='sample', policy_seed=0)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    for seed in args.seeds:
        guard()
        for name, digest in files.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Changed frozen file: ' + name)
        print('START', seed, 'C_free_GiB', round(shutil.disk_usage('/mnt/c').free/1024**3, 2), flush=True)
        cmd = ['xvfb-run', '-a', sys.executable, '-u', __file__, str(args.out), str(seed),
               '--worker', '--ticks', str(args.ticks)]
        if args.stop_at_tools:
            cmd.append('--stop-at-tools')
        if args.require_tools:
            cmd.append('--require-tools')
        subprocess.run(cmd, check=True)
        guard()
        print('CLOSED', seed, flush=True)
    (args.out/'complete.json').write_text(json.dumps(args.seeds))


if __name__ == '__main__':
    main()
