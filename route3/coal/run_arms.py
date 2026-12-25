"""Serial natural-spawn comparison. Launch via run_map_test.py on Windows."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import deque
import random
import subprocess
import sys
import shutil
import numpy as np
from return_home import HERE, RecoveryDay, run, guard, torch
from joint_night import EVAL_SEEDS
from legacy import WEIGHTS

ARMS=('rules','bc','dapg')


def signature():
    root=HERE.parents[1]
    source={Path(__file__).resolve()}
    for mod in tuple(sys.modules.values()):
        f=getattr(mod,'__file__',None)
        if f and str(f).endswith('.py') and str(f).startswith(str(root)+'/'):
            source.add(Path(f).resolve())
    source.update(WEIGHTS.values())
    files={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(source) if root in p.parents}
    return dict(version_sha=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                files=files,seeds=list(EVAL_SEEDS),arms=list(ARMS),
                action_repeat=1,resolution=128,strip_reward=True,log_target=3,
                fusion=False,natural=True,offline_waypoints=False)


def policy(arm,version):
    class Compare(RecoveryDay):
        mode=arm
        use_dapg=arm=='dapg'

        def __init__(self):
            super().__init__()
            self.night.fusion=False
            self.spawn=None
            self.last_hp=None
            self.heights=deque(maxlen=18)
            self.damage=[]
            assert self.night.adaptive and self.night.mode==arm
            net=self.night.policy
            assert (net is None)==(arm=='rules')
            if net is not None:
                assert not net.training and not any(w.requires_grad for w in net.parameters())

        def advance(self,t,s,placed):
            if self.spawn is None:
                self.spawn=[float(s[k]) for k in ('x','y','z','yaw','pitch')]
            if self.last_hp is not None and s['life']<self.last_hp:
                self.damage.append([t,self.phase,float(self.last_hp-s['life']),
                                    round(float(max(self.heights)-s['y']),2)])
            self.heights.append(s['y'])
            self.last_hp=s['life']
            return super().advance(t,s,placed)

        def summary(self,t,s):
            result=super().summary(t,s)
            assert self.night.imitation is None and self.night.cases is None
            assert self.night.raw==self.night.choices
            return dict(result,arm=arm,version_sha=version,spawn=self.spawn,damage=self.damage)
    return Compare


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',required=True)
    p.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    p.add_argument('--arm',choices=ARMS)
    args=p.parse_args()
    if not args.folder.isalnum() or not args.folder.startswith('arms'):
        p.error('Use a new folder name starting with arms')
    out=HERE/args.folder
    out.mkdir(exist_ok=True)
    config=signature()
    manifest=out/'manifest.json'
    if not manifest.exists() and args.worker is None:
        manifest.write_text(json.dumps(config,indent=2))
    if json.loads(manifest.read_text())!=config:
        raise RuntimeError('Source or weight mismatch, refusing to mix versions')
    version=config['version_sha']
    torch.set_num_threads(2)
    if args.worker is not None:
        if not args.arm:p.error('Missing worker arm')
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        run(args.worker,policy(args.arm,version),out/args.arm)
        return
    def score():
        subprocess.run([sys.executable,'-B',str(HERE/'report_arms.py'),str(out)],check=True)
    print('VERSION',version,'SEEDS',EVAL_SEEDS,flush=True)
    for i,seed in enumerate(EVAL_SEEDS):
        offset=i%len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            guard()
            if shutil.disk_usage(HERE).free<4*2**30:
                raise RuntimeError('Less than 4 GiB on the results drive')
            dest=out/arm/str(seed)
            dest.parent.mkdir(exist_ok=True)
            result=dest/'result.json'
            if not result.exists():
                if dest.exists() and any(dest.iterdir()):
                    raise RuntimeError(f'Preserve incomplete data before resuming {dest}')
                print('START',seed,arm,flush=True)
                subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,
                                '--folder',args.folder,'--arm',arm,'--worker',str(seed)],check=True)
                guard()
            record=json.loads(result.read_text())
            assert record['done'] and record['version_sha']==version
            assert record['seed']==seed and record['arm']==arm
            print('CLOSED',seed,arm,flush=True)
            score()
    guard()
    print('COMPLETE',len(ARMS)*len(EVAL_SEEDS),flush=True)


if __name__=='__main__':main()
