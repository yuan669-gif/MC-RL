"""Replay recorded spawn poses, one Minecraft process at a time (WSL)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'diagnostics/wood_generalization_20261212'
CODE = ROOT / 'experiments/wood_feedback_20261210/code'
WEIGHTS = ROOT / 'experiments/wood_single_bc_20261211/best.pt'


def guard():
    for _ in range(16):
        if shutil.disk_usage('/mnt/c').free < 7 * 1024**3:
            raise RuntimeError('Less than 7 GiB free on C:')
        jobs = [line for line in subprocess.check_output(['ps','-eo','pid=,stat=,comm='], text=True).splitlines()
                if int(line.split()[0]) != os.getpid() and not line.split()[1].startswith('Z')
                and line.split()[2].startswith(('java','python','Xvfb'))]
        if not jobs:
            return
        time.sleep(1)
    raise RuntimeError('Still running: ' + str(jobs))


def run(seed, out):
    sys.argv.extend(['--code-dir',str(CODE)])
    from benchmark_wood import run_episode, torch
    from test_wood_close_motion import PositionedSurvival, SurviveDayWrapper, require_java8
    torch.set_num_threads(1)
    require_java8()
    case = BASE / str(seed) / f'argmax_{seed}'
    initial = json.loads((case / 'initial.json').read_text())['state']
    pose = {k:initial[k] for k in ('x','y','z','yaw','pitch')}
    env = SurviveDayWrapper(PositionedSurvival(seed,pose).make(), action_repeat=1,strip_reward=True)
    run_episode(seed,'argmax',2400,out / str(seed),checkpoint=WEIGHTS,env=env,single_pickup=True,navigation=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('seeds',type=int,nargs='+')
    parser.add_argument('--worker', action='store_true')
    args=parser.parse_args()
    if args.worker:
        return run(args.seeds[0],args.out)
    manifest=json.loads((BASE/'manifest.json').read_text())
    files=dict(manifest['files'])
    for name in list(files)+['wood_shore_escape.py',Path(__file__).name]:
        sha=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if name in files and name!='benchmark_wood.py' and sha!=files[name]:
            raise RuntimeError('Changed baseline file '+name)
        files[name]=sha
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'manifest.json').write_text(json.dumps(dict(files=files,seeds=args.seeds,training=False,
        standard_observations=True,budget=2400,starting_poses_from=str(BASE),navigation=True),indent=2))
    for seed in args.seeds:
        guard()
        print('START',seed,'C_free_GiB',round(shutil.disk_usage('/mnt/c').free/1024**3,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,str(args.out),str(seed),'--worker'],check=True)
        guard()
        print('CLOSED',seed,flush=True)
    (args.out/'complete.json').write_text(json.dumps(args.seeds))


if __name__=='__main__':
    main()
