"""Natural spawn/terrain and animals. Supply one tool to isolate the hunting phase."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pursuit import Tracker, guard, load_models, snapshot, MEAT_ITEMS, HERE, pov_array
from wood_exploration import Exploration
from wood_shore_escape import shore_features


class FieldTracker(Tracker):
    def __init__(self, models):
        super().__init__(models)
        self.hazards = Exploration()
        self.scan = []
        self.heading = None
        self.until = 0
        self.last_move = None
        self.blocked = 0

    def choose(self, obs, tick):
        row, motion = super().choose(obs, tick)
        s = snapshot(obs)
        im = pov_array(obs)
        water, _ = shore_features(im)
        pos = (s['x'],s['z'])
        yaw = s['yaw']
        if self.last_move:
            self.blocked = self.blocked+1 if math.dist(pos,self.last_move)<.12 else 0
        self.last_move = None
        row.update(water=water, blocked=self.blocked, life=s['life'], air=s['air'])

        def steer(kind, angle, forward=False):
            row['action'] = kind
            camera = np.array([np.clip(10-s['pitch'],-15,15),angle],np.float32)/4
            if forward:
                self.last_move = pos
            return row,dict(camera=camera,forward=int(forward),jump=int(forward and self.blocked>0))

        if row['action'] in ('stop','equip'):
            return row,motion
        escape = self.hazards.hazard(im,s,tick,row)
        if escape or self.blocked>=4 or water>.22 and motion.get('forward'):
            self.scan.clear()
            self.heading = None
            self.blocked = 0
            self.last_seen = self.far_lock = -100
            self.recent.clear()
            if escape=='back':
                row['action']='retreat'
                return row,dict(back=1)
            return steer('avoid',30)
        if row['action']!='search':
            self.scan.clear()
            self.heading = None
            if motion.get('forward'):
                self.last_move = pos
            return row,motion

        # Search from a new position after each full scan. Prefer open
        # grassland over shorelines and dense foliage.
        if tick>=self.until:
            self.heading = None
        if self.heading is None:
            if abs(s['pitch']-10)>5:
                return steer('level',0)
            r,g,b = im.astype(float).transpose(2,0,1)
            grass = ((g>1.08*r)&(g>1.2*b)&(g>50))[34:52,17:47].mean()
            sky = ((b>r*1.15)&(b>g)&(b>155))[8:27,17:47].mean()
            self.scan.append((float(grass+.55*sky-2*water),yaw))
            if len(self.scan)<12:
                return steer('survey',30)
            self.heading = max(self.scan,key=lambda q:q[0])[1]
            self.scan.clear()
            self.until = tick+128
        delta = (self.heading-yaw+180)%360-180
        if abs(delta)>16:
            return steer('turn',30 if delta>0 else -30)
        return steer('explore',delta,True)


def run(out,seed,ticks):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    require_java8()
    from minerl.herobraine.hero import handlers as h
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]

    tracker = FieldTracker(load_models())
    out.mkdir()
    frames, actions = [], Counter()
    env = SurviveDayWrapper(Field(seed).make(),action_repeat=1,strip_reward=True)
    try:
        obs = env.reset()
        assert set(obs) <= {'pov','inventory','equipped_items','life_stats','location_stats'}
        assert snapshot(obs)['meat']==0
        with (out/'trace.jsonl').open('w',buffering=1) as f:
            for tick in range(ticks):
                if tick%4==0:
                    row,motion = tracker.choose(obs,tick)
                    frames.append(obs['pov'].copy())
                    actions[row['action']] += 1
                    f.write(json.dumps(row)+'\n')
                action = env.action_space.no_op()
                action.update(motion)
                if tick%4>=row.get('walk_ticks',4):
                    action['forward']=0
                if tick%4:
                    action['equip']='none'
                obs,_,done,_ = env.step(action)
                state = snapshot(obs)
                if done or state['meat'] or row['action']=='stop':
                    break
        np.savez_compressed(out/'frames.npz',frames=np.stack(frames),ticks=np.arange(len(frames))*4)
        result = dict(seed=seed,ticks=tick+1,actions=dict(actions),life=state['life'],
                      meat={k:state[k] for k in MEAT_ITEMS if state[k]},standard_only=True,
                      supplied_animal=False,supplied_sword=True,flat=False)
        (out/'result.json').write_text(json.dumps(result,indent=2))
        print('PILOT',result,flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('seeds',type=int,nargs='+')
    p.add_argument('--ticks',type=int,default=1200)
    p.add_argument('--worker',action='store_true')
    args = p.parse_args()
    out = HERE/args.out
    if args.worker:
        return run(out/str(args.seeds[0]),args.seeds[0],args.ticks)
    out.mkdir()
    files = [HERE/name for name in ('pursuit.py','terrain.py','hunt_probe.py')]
    def digests():
        return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    frozen = digests()
    (out/'config.json').write_text(json.dumps(dict(files=frozen,seeds=args.seeds,ticks=args.ticks),indent=2))
    for seed in args.seeds:
        guard()
        assert digests()==frozen
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,args.out,
                        str(seed),'--worker','--ticks',str(args.ticks)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
