"""Controlled 128 RGB test. Reuse the previous tracker without changing its files."""
import argparse
from collections import Counter
import json
import shutil
import subprocess
import sys
import cv2
import numpy as np
import torch
from pursuit import Tracker, snapshot, MEAT_ITEMS, guard, load_models
from native_rgb import load_native
from compare_resolution import score
from train_native import RUN,digest

OUT = RUN.parent/'pilot_01'
CASES = {'Cow':8510,'Pig':8511,'Sheep':8512}
CHECKPOINT = RUN/'candidate.pt'


class Peak:
    """Supply the native peak to the frozen 32x32 tracker interface."""
    def scores(self,images):
        assert tuple(images.shape)==(1,64,64,3)
        return self.heat


class NativeTracker:
    def __init__(self):
        self.rgb,self.head,self.cutoff = load_native(CHECKPOINT)
        _,_,close,cfg = load_models()
        self.peak = Peak()
        self.tracker = Tracker((self.peak,self.cutoff,close,cfg))

    def choose(self,obs,tick):
        assert set(obs)<={'pov','inventory','equipped_items','life_stats','location_stats'}
        im = np.ascontiguousarray(obs['pov'])
        assert im.shape==(128,128,3)
        x,y,p,kind,_ = score(self.rgb,self.head,im,'native128',self.cutoff)
        self.peak.heat = torch.zeros(1,32,32)
        if x>=0:
            self.peak.heat[0,y//4,x//4] = p
        low = cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        row,motion = self.tracker.choose(dict(obs,pov=low),tick)
        row.update(native_xy=[x,y],predicted=kind)
        return row,motion


def run(animal):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    require_java8()
    class Flat(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),
                    h.AgentStartPlacement(x=.5,y=64.,z=.5,yaw=0.,pitch=10.)]
        def create_server_world_generators(self):
            return [h.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            return [h.DrawingDecorator('<DrawEntity x="2" y="64" z="5" type="%s"/>'%animal)]
    path = OUT/animal
    path.mkdir()
    tracker = NativeTracker()
    env = SurviveDayWrapper(Flat(CASES[animal],resolution=(128,128)).make(),action_repeat=1,strip_reward=True)
    rows,frames = [],[]
    try:
        obs = env.reset()
        assert snapshot(obs)['meat']==0
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for tick in range(480):
                if tick%4==0:
                    row,motion = tracker.choose(obs,tick)
                    frames.append(obs['pov'].copy())
                    rows.append(row)
                    f.write(json.dumps(row)+'\n')
                action = env.action_space.no_op()
                action.update(motion)
                if tick%4>=row.get('walk_ticks',4):
                    action['forward']=0
                if tick%4:
                    action['equip']='none'
                obs,_,done,_ = env.step(action)
                s = snapshot(obs)
                if done or s['meat'] or row['action']=='stop':
                    break
        np.savez_compressed(path/'frames.npz',frames=np.stack(frames),ticks=np.arange(len(rows))*4)
        result = dict(species=animal,seed=CASES[animal],resolution=128,ticks=tick+1,
                      standard_only=True,flat=True,supplied_animal=True,supplied_sword=True,
                      actions=dict(Counter(r['action'] for r in rows)),seen=sum(r['seen'] for r in rows),
                      attempts=[r['tick'] for r in rows if r['action']=='attempt'],
                      meat={k:s[k] for k in MEAT_ITEMS if s[k]})
        (path/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',result,flush=True)
    finally:
        env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',choices=CASES)
    args = parser.parse_args()
    if args.worker:
        run(args.worker)
    else:
        guard()
        OUT.mkdir()
        sha = digest(CHECKPOINT)
        (OUT/'config.json').write_text(json.dumps(dict(seeds=CASES,sha256=sha,budget=480),indent=2))
        for animal in CASES:
            guard()
            assert digest(CHECKPOINT)==sha
            print('START',animal,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',animal],check=True)
            guard()
            print('CLOSED',animal,flush=True)
