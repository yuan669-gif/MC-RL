"""Isolated follow-up to field_01. Reuse the unchanged game loop and observation adapter."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import numpy as np
import field_native as field
from terrain import FieldTracker, shore_features, pov_array
from hunt_probe import HERE,ROOT,guard

BASE = HERE/'native_128'
PREV = BASE/'field_01'
OUT = BASE/'field_02'
WEIGHTS = BASE/'transfer_01/public_then_local/candidate.pt'
SHA = 'dae50fde43d60e82df3d38b1ff591cbb4edda6cee87a0fe18da9fb535e2a5b97'
SEEDS = field.OLD+field.NEW
TIMEOUT = 80

class Idle:
    def __init__(self):
        self.start = None

    def observe(self,row):
        tick,pos = row['tick'],row['xyz']
        if row['action'] in ('stop','equip','retreat','avoid','survey','turn','level','explore','attempt','collect'):
            self.start = None
            return 0
        if self.start is None or math.dist(pos,self.start[1])>.35:
            self.start = tick,pos
        return tick-self.start[0]


class ShiftTracker(FieldTracker):
    def __init__(self,models):
        super().__init__(models)
        self.idle = Idle()
        self.origin = None
        self.rounds = 0

    def choose(self,obs,tick):
        s = field.snapshot(obs)
        pos = (s['x'],s['z'])
        if self.origin is not None and (math.dist(pos,self.origin)>=3 or tick>=self.deadline):
            self.origin = None
            self.last_move = None
            self.blocked = 0
        if self.origin is None:
            row,motion = super().choose(obs,tick)
            row['idle_ticks'] = self.idle.observe(row)
            if row['idle_ticks']<TIMEOUT:
                return row,motion
            # Drop stale tracking state but retain hazard awareness.
            hazards = self.hazards
            super().__init__((self.visual,self.threshold,self.net,self.cfg))
            self.hazards = hazards
            self.idle = Idle()
            self.rounds += 1
            self.origin = pos
            self.deadline = tick+72
            self.turns = 3
            self.sign = 1 if self.rounds%2 else -1
            row['timeout'] = True
        else:
            # Ignore animal proposals only during a short change of viewpoint.
            row = dict(tick=tick,xyz=[s['x'],s['y'],s['z']],yaw=s['yaw'],pitch=s['pitch'],
                       seen=False,confirmed=False,ready=False,life=s['life'],air=s['air'],
                       hand=s['hand'],confidence=0.,suppressed=True)
            if s['life']<10 or s['air']<290:
                row['action']='stop'
                return row,{}
        im = pov_array(obs)
        water,_ = shore_features(im)
        row['water'] = water
        row['shift'] = self.rounds
        if self.last_move is not None:
            self.blocked = self.blocked+1 if math.dist(pos,self.last_move)<.12 else 0
        self.last_move = None
        row['blocked'] = self.blocked
        escape = None if row.get('timeout') else self.hazards.hazard(im,s,tick,row)
        if escape == 'back':
            row['action'] = 'retreat'
            return row,dict(back=1)
        if escape or self.blocked>=3 or water>.22:
            self.turns = max(self.turns,2)
            self.blocked = 0
        if self.turns:
            self.turns -= 1
            row['action'] = 'avoid' if escape else 'shift_turn'
            angle = 30 if escape else self.sign*30
            return row,dict(camera=np.array([np.clip(10-s['pitch'],-15,15),angle],np.float32)/4)
        self.last_move = pos
        row['action'] = 'shift_walk'
        return row,dict(forward=1,jump=int(self.blocked>0))


def replay():
    for seed in SEEDS:
        rows = (PREV/str(seed)/'trace.jsonl').read_text().splitlines()
        watch = Idle()
        trace = [(r['tick'],watch.observe(r)) for r in map(json.loads,rows)]
        triggers = [t for t,n in trace if n==TIMEOUT]
        print('REPLAY',seed,max(n for _,n in trace),triggers,flush=True)
        assert bool(triggers)==(seed not in (8520,9131))


def manifest():
    files = field.manifest()
    for f in [HERE/'field_transfer.py',BASE/'transfer_01/config.json',WEIGHTS.parent/'selection.json']:
        files[str(f.relative_to(ROOT))] = field.digest(f)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=SEEDS)
    args = parser.parse_args()
    assert field.digest(WEIGHTS)==SHA
    reference = json.loads((PREV/'config.json').read_text())
    assert all(field.digest(ROOT/k)==v for k,v in reference['files'].items())
    assert reference['budget']==field.LIMIT
    field.OUT = OUT
    field.CHECKPOINT = WEIGHTS
    field.FieldTracker = ShiftTracker
    if args.worker:
        assert manifest()==json.loads((OUT/'config.json').read_text())['files']
        return field.run(args.worker)
    guard()
    replay()
    frozen = manifest()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(dict(old=field.OLD,new=field.NEW,budget=field.LIMIT,
        files=frozen,timeout=TIMEOUT,shift_ticks=72,shift_blocks=3,reference='field_01'),indent=2))
    for seed in SEEDS:
        guard()
        assert manifest()==frozen
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        guard()
        assert manifest()==frozen
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
