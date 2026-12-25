"""Frozen second pass. Use identical seeds, field runner, and first-meat endpoint."""
import argparse
import json
import shutil
import subprocess
import sys
import cv2
import numpy as np
import torch
import course_hunt as old
from course_hunt import BASE, HERE, ROOT, EVAL_SEEDS, field, guard, score, ShiftTracker
from hunt_search import FlashCheck, Relocate, background

OUT = BASE/'course_hunt_02'


class SearchHunter(old.FilteredHunter):
    def __init__(self):
        super().__init__()
        self.tracker.hazards = FlashCheck()
        self.roam = Relocate()

    def choose(self, obs, tick):
        assert set(obs)<={'pov','inventory','equipped_items','life_stats','location_stats'}
        im = np.ascontiguousarray(obs['pov'])
        assert im.shape==(128,128,3)
        x,y,p,kind,_ = score(self.rgb,self.head,im,'native128',self.cutoff)
        reject = background(im,x,y) if p>=self.cutoff else ''
        low = cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        state = field.snapshot(obs)
        self.roam.watch(tick,state,x,0 if reject else p)
        hazard = self.tracker.hazards
        if self.roam.active and state['life']>=10 and state['air']>=290 and state['hand']=='wooden_sword':
            row = dict(tick=tick,xyz=[state['x'],state['y'],state['z']],yaw=state['yaw'],
                       pitch=state['pitch'],life=state['life'],air=state['air'],hand=state['hand'],
                       seen=False,confirmed=False,ready=False,confidence=0.,suppressed=True,roam=True)
            escape = hazard.hazard(low,state,tick,row)
            if escape:
                self.roam.reset()
                row['action'] = 'retreat' if escape=='back' else 'avoid'
                motion = dict(back=1) if escape=='back' else dict(camera=np.array([0.,7.5],np.float32))
            else:
                row,motion = self.roam.step(low,state,row)
        else:
            self.peak.heat = torch.zeros(1,32,32)
            if x>=0 and not reject:
                self.peak.heat[0,y//4,x//4] = p
            if getattr(self,'was_roaming',False):
                self.tracker = ShiftTracker((self.peak,self.cutoff,self.tracker.net,self.tracker.cfg))
                self.tracker.hazards = hazard
            row,motion = self.tracker.choose(dict(obs,pov=low),tick)
        if 'flash_pixels' in row:
            row['action'],motion = 'flash_check',{}
        if row['action']=='attempt':
            hazard.last_attempt = tick
            self.roam.last_good = tick
        self.was_roaming = bool(row.get('roam'))
        row.update(native_xy=[x,y],predicted=kind,raw_score=p,reject=reject)
        assert not (reject and row['seen'])
        return row,motion


def manifest():
    cfg = old.manifest()
    assert cfg==json.loads((old.OUT/'config.json').read_text())
    assert cfg['budget']==field.LIMIT==1200 and not cfg['training']
    for f in (HERE/'hunt_search.py',HERE/'course_retest.py',HERE/'check_retest.py',BASE/'search_check.json'):
        cfg['files'][str(f.relative_to(ROOT))] = field.digest(f)
    check = json.loads((BASE/'search_check.json').read_text())
    assert check['hash']==field.digest(HERE/'hunt_search.py') and check['passed']
    return dict(cfg,reference='course_hunt_01',ground=True,filter='vegetation+ground',
                flash_check=True,relocate_after=144,gate=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    args = parser.parse_args()
    cfg = manifest()
    path = OUT/'config.json'
    if args.worker:
        assert json.loads(path.read_text())==cfg
        field.NativeField,field.OUT = SearchHunter,OUT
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
