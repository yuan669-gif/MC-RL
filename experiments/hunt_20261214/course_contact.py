"""Fourth frozen diagnostic. Add first-contact continuity ahead of post-hit tracking."""
import argparse
import json
import shutil
import subprocess
import sys
import course_target as prev
from course_target import BASE, HERE, ROOT, EVAL_SEEDS, field, guard
from first_contact import Contact

OUT = BASE/'course_hunt_04'


class ContactHunter(prev.TargetHunter):
    def __init__(self):
        super().__init__()
        self.contact = Contact()

    def choose(self,obs,tick):
        saved = (self.tracker.last_try,self.tracker.last_attempt_pos,self.tracker.repeats,
                 self.tracker.hazards.last_attempt,self.roam.last_good,self.memory.pending)
        row,motion = super().choose(obs,tick)
        row,motion = self.contact.adjust(obs['pov'],row,motion)
        if row.get('pre_action')=='attempt':
            (self.tracker.last_try,self.tracker.last_attempt_pos,self.tracker.repeats,
             self.tracker.hazards.last_attempt,self.roam.last_good,self.memory.pending) = saved
        if row['action']=='leave_bank':
            self.tracker.last_seen = self.tracker.far_lock = self.tracker.last_pale = -100
            self.tracker.recent.clear()
            self.tracker.sightings.clear()
            self.tracker.patch_heading = None
            self.roam.last_good = saved[4]
            self.roam.previous = None
            self.contact.reset()
        if row['action'] in ('leave_bank','center_fleece'):
            pos = (row['xyz'][0],row['xyz'][2]) if motion.get('forward') else None
            self.tracker.last_move = self.tracker.last_pos = pos
            if pos:
                self.tracker.last_step = tick
        return row,motion


def config():
    cfg = prev.config()
    assert cfg==json.loads((prev.OUT/'config.json').read_text())
    check = BASE/'contact_check.json'
    results = json.loads(check.read_text())
    assert results['hash']==field.digest(HERE/'first_contact.py')
    assert results['totals']==dict(labeled_hit=390,animal=46,bank_attempt=6,bank_blocked=6,
                                   bank_lost=0,lost=0)
    for f in (HERE/'course_contact.py',HERE/'first_contact.py',HERE/'check_contact.py',check):
        cfg['files'][str(f.relative_to(ROOT))] = field.digest(f)
    return dict(cfg,reference='course_hunt_03',first_contact=True,bank_veto=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    args = parser.parse_args()
    cfg = config()
    path = OUT/'config.json'
    if args.worker:
        assert json.loads(path.read_text())==cfg
        field.NativeField,field.OUT = ContactHunter,OUT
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
