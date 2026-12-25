"""Test natural spawns or recorded poses, one Minecraft process at a time (WSL)."""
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


def run(seed, out, natural, poses, ticks, fixture):
    sys.argv.extend(['--code-dir',str(CODE)])
    from benchmark_wood import run_episode, torch
    from survive_day.survive_specs import require_java8
    torch.set_num_threads(1)
    require_java8()
    env = None
    if not natural:
        from test_wood_close_motion import PositionedSurvival, SurviveDayWrapper
        case = poses / str(seed)
        if not (case / 'initial.json').exists():
            case = case / f'argmax_{seed}'
        initial = json.loads((case / 'initial.json').read_text())['state']
        pose = {k:initial[k] for k in ('x','y','z','yaw','pitch')}
        env = SurviveDayWrapper(PositionedSurvival(seed,pose).make(), action_repeat=1,strip_reward=True)
    if fixture:
        # Diagnostic only: replay the recorded takeoff with the normal action
        # expander and queue. The controller receives the next real observation.
        from benchmark_wood import BatchWoodProbe, plain_state
        choose = BatchWoodProbe.choose
        def start_with_jump(self, observation, state):
            if self.mem.ticks == 0:
                self.probe = dict(state=plain_state(state), proposed=None, input_index=None,
                                  fixture_action='forward_jump')
                return 'forward_jump'
            return choose(self, observation, state)
        BatchWoodProbe.choose = start_with_jump
    run_episode(seed,'argmax',ticks,out / str(seed),checkpoint=WEIGHTS,env=env,single_pickup=True,navigation=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('seeds',type=int,nargs='+')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--ticks', type=int, default=2400)
    parser.add_argument('--jump-fixture', action='store_true')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--natural', action='store_true', help='Use the course environment default spawn.')
    start.add_argument('--poses-from', type=Path, default=BASE)
    args=parser.parse_args()
    if not 1 <= args.ticks <= 2400:
        parser.error('Use a budget between 1 and 2400 ticks.')
    if args.jump_fixture and (args.natural or args.ticks > 336 or len(args.seeds) != 1):
        parser.error('Takeoff fixture requires one recorded pose and at most 336 ticks.')
    if args.worker:
        return run(args.seeds[0],args.out,args.natural,args.poses_from,args.ticks,args.jump_fixture)
    manifest=json.loads((BASE/'manifest.json').read_text())
    files=dict(manifest['files'])
    for name in list(files)+['wood_shore_escape.py','wood_foliage.py','wood_exploration.py',Path(__file__).name]:
        sha=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if name in files and name not in ('benchmark_wood.py','wood_single_controller.py') and sha!=files[name]:
            raise RuntimeError('Changed baseline file '+name)
        files[name]=sha
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'manifest.json').write_text(json.dumps(dict(files=files,seeds=args.seeds,training=False,
        standard_observations=True,budget=args.ticks,starting_poses_from='natural' if args.natural else str(args.poses_from),
        navigation=True,mode='argmax',action_repeat=1,jump_fixture=args.jump_fixture),indent=2))
    for seed in args.seeds:
        guard()
        for name, expected in files.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
                raise RuntimeError('File changed during frozen evaluation: '+name)
        print('START',seed,'C_free_GiB',round(shutil.disk_usage('/mnt/c').free/1024**3,2),flush=True)
        cmd = ['xvfb-run','-a',sys.executable,'-u',__file__,str(args.out),str(seed),'--worker','--ticks',str(args.ticks)]
        if args.natural:
            cmd.append('--natural')
        else:
            cmd.extend(['--poses-from',str(args.poses_from)])
        if args.jump_fixture:
            cmd.append('--jump-fixture')
        subprocess.run(cmd,check=True)
        guard()
        print('CLOSED',seed,flush=True)
    (args.out/'complete.json').write_text(json.dumps(args.seeds))


if __name__=='__main__':
    main()
