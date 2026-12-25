"""Fifth isolated hunt diagnostic. Keep original detector for search; verify before striking."""
import argparse
import json
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
import course_contact as prev
from course_contact import HERE, ROOT, BASE, field, guard, EVAL_SEEDS
from compare_resolution import crop
from first_contact import Contact

OUT = BASE/'course_hunt_05'
MIN_VERIFY = .90


class BrightContact(Contact):
    def reset(self):
        super().reset()
        self.bright = -1000

    def associate(self,im,row):
        patch = super().associate(im,row)
        if patch is None:
            self.bright = -1000
            return None
        x,y,u,v = patch['box']
        rgb = im[y:v+1,x:u+1]
        grey = rgb[:,:,0][(np.ptp(rgb,axis=2)==0)&(rgb[:,:,0]>=95)]
        if len(grey) and np.percentile(grey,90)>=145:
            self.bright = row['tick']
        if row['tick']-self.bright>16:
            row['dim_region'] = True
            return None
        return patch


def pit(im):
    # Exposed neutral stone under a dirt rim with little grass at the feet.
    r,g,b = im.astype(np.int16).transpose(2,0,1)
    bottom = np.s_[78:124,30:98]
    stone = ((np.ptp(im,axis=2)<=2)&(r>=24)&(r<150))[bottom].mean()
    dirt = ((r>=g+12)&(g>=b+7)&(g<120))[50:].mean()
    grass = ((g>r*1.06)&(g>b*1.15))[bottom].mean()
    return bool(stone>.14 and dirt>.12 and grass<.40)


@torch.inference_mode()
def verify(net,im,xy):
    return float(net.verifier(torch.from_numpy(crop(im,*xy,1)[None])).sigmoid().item())


class GuardedHunter(prev.ContactHunter):
    def __init__(self):
        super().__init__()
        self.contact = BrightContact()
        self.turns = 0

    def choose(self,obs,tick):
        was_scanning = self.roam.active
        saved = (self.tracker.last_try,self.tracker.last_attempt_pos,self.tracker.repeats,
                 self.tracker.hazards.last_attempt,self.roam.last_good,self.memory.pending)
        row,motion = super().choose(obs,tick)
        im = obs['pov']
        if row['action'] in ('equip','stop','avoid','retreat','flash_check') or row['air']<300:
            self.turns = 0
            return row,motion
        if was_scanning and row['action']=='leave_bank':
            # watch() saw the false peak and dropped active, but its scan is intact.
            # Discard that peak before consuming this view, without restarting at zero.
            self.roam.active = True
            self.was_roaming = True
            row['resume_scan'] = True
            state = field.snapshot(obs)
            row,motion = self.roam.step(cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA),state,row)
        reject = False
        if row['action']=='attempt':
            row['verifier'] = verify(self.rgb,im,row['native_xy'])
            reject = row['verifier']<MIN_VERIFY
        danger = pit(im) and 'target' not in row
        if danger and not self.turns and (motion.get('forward') or row['action']=='attempt'):
            self.turns = 3
            row['pit_start'] = True
        if not self.turns and not reject:
            return row,motion
        if row['action']=='attempt':
            (self.tracker.last_try,self.tracker.last_attempt_pos,self.tracker.repeats,
             self.tracker.hazards.last_attempt,self.roam.last_good,self.memory.pending) = saved
        row['guard_pre'] = row['action']
        row.pop('walk_ticks',None)
        self.tracker.last_move = self.tracker.last_pos = None
        self.tracker.last_seen = self.tracker.far_lock = self.tracker.last_pale = -100
        self.tracker.recent.clear()
        self.tracker.sightings.clear()
        self.tracker.patch_heading = None
        self.contact.reset()
        if self.turns:
            self.turns-=1
            self.roam.reset()
            self.roam.active = True
            self.roam.last_good = tick-144
            self.roam.previous = None
            self.was_roaming = True
            row['action']='pit_turn'
        else:
            row['action']='reject_attack'
        return row,dict(camera=np.array([np.clip(8-row['pitch'],-12,12),30],np.float32)/4)


def config():
    cfg = prev.config()
    assert cfg==json.loads((prev.OUT/'config.json').read_text())
    for f in (HERE/'course_guarded.py',HERE/'review_scan.py',HERE/'review_verifier.py',
              HERE/'decision_review.py',BASE/'decision_review/frozen.json'):
        cfg['files'][str(f.relative_to(ROOT))] = field.digest(f)
    return dict(cfg,reference=prev.OUT.name,verify_attack=MIN_VERIFY,bright_support=16,
                resume_scan=True,pit_turns=3)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    args=p.parse_args()
    cfg=config()
    if args.worker:
        assert cfg==json.loads((OUT/'config.json').read_text())
        field.NativeField,field.OUT=GuardedHunter,OUT
        return field.run(args.worker)
    guard()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    for seed in EVAL_SEEDS:
        guard()
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
