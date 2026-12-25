"""Serial first-meat retest, same frozen base as course_retest with RGB target memory."""
import argparse
import json
import shutil
import subprocess
import sys

import course_retest as prev
from course_retest import ROOT, BASE, HERE, field, guard, EVAL_SEEDS
from follow_target import TargetMemory

OUT = BASE/'course_hunt_03'


class TargetHunter(prev.SearchHunter):
    def __init__(self):
        super().__init__()
        self.memory = TargetMemory()

    def choose(self,obs,tick):
        tracker = self.tracker
        saved = (tracker.last_try,tracker.last_attempt_pos,tracker.repeats,
                 tracker.hazards.last_attempt,self.roam.last_good)
        row,motion = super().choose(obs,tick)
        row,motion = self.memory.adjust(obs['pov'],row,motion)
        if row.get('original_action')=='attempt':
            (self.tracker.last_try,self.tracker.last_attempt_pos,self.tracker.repeats,
             self.tracker.hazards.last_attempt,self.roam.last_good) = saved
        if row['action']=='track_target':
            pos = (row['xyz'][0],row['xyz'][2]) if motion['forward'] else None
            self.tracker.last_move = self.tracker.last_pos = pos
            if pos:
                self.tracker.last_step = tick
        return row,motion


def config():
    cfg = prev.manifest()
    assert cfg==json.loads((prev.OUT/'config.json').read_text())
    check = BASE/'target_check.json'
    assert json.loads(check.read_text())['hash']==field.digest(HERE/'follow_target.py')
    for f in (HERE/'course_target.py',HERE/'follow_target.py',HERE/'check_target.py',check):
        cfg['files'][str(f.relative_to(ROOT))] = field.digest(f)
    return dict(cfg,reference='course_hunt_02',target_ticks=48)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    args = parser.parse_args()
    cfg = config()
    path = OUT/'config.json'
    if args.worker:
        assert json.loads(path.read_text())==cfg
        field.NativeField,field.OUT = TargetHunter,OUT
        return field.run(args.worker)
    guard()
    OUT.mkdir(exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text())==cfg
    else:
        path.write_text(json.dumps(cfg,indent=2))
    for seed in EVAL_SEEDS:
        guard()
        if (OUT/str(seed)/'result.json').exists():
            continue
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
