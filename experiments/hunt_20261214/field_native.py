"""Frozen RGB field validation. Course spawn, terrain and animals, one starting tool."""
import argparse
from collections import Counter
import json
import shutil
import subprocess
import sys
import numpy as np
from pilot_native import NativeTracker, Peak, CHECKPOINT, load_native, digest
from terrain import FieldTracker
from pursuit import snapshot, MEAT_ITEMS
from hunt_probe import HERE, ROOT, RUN, guard, load_models

OUT = HERE/'native_128/field_01'
OLD = (8520,8521,8522)
NEW = (9130,9131,9132)
LIMIT = 1200


class NativeField(NativeTracker):
    def __init__(self):
        self.rgb,self.head,self.cutoff = load_native(CHECKPOINT)
        _,_,close,cfg = load_models()
        self.peak = Peak()
        self.tracker = FieldTracker((self.peak,self.cutoff,close,cfg))


def manifest():
    files = [HERE/f for f in ('field_native.py','pilot_native.py','native_rgb.py','hunt_probe.py',
                               'terrain.py','pursuit.py','compare_resolution.py','split_rgb.py')]
    files += [CHECKPOINT,HERE/'flock_train_02/candidate.pt',HERE/'flock_train_03/candidate.pt',
              RUN/'weights/visual.pt',RUN/'training/candidate.pt',
              ROOT/'wood_exploration.py',ROOT/'wood_shore_escape.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in files}


def run(seed):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    require_java8()
    from minerl.herobraine.hero import handlers as h
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
    agent = NativeField()
    path = OUT/str(seed)
    path.mkdir()
    frames,rows = [],[]
    env = SurviveDayWrapper(Field(seed,resolution=(128,128)).make(),action_repeat=1,strip_reward=True)
    try:
        obs = env.reset()
        assert snapshot(obs)['meat']==0
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for tick in range(LIMIT):
                if tick%4==0:
                    row,motion = agent.choose(obs,tick)
                    row['motion'] = {k:np.asarray(v).tolist() for k,v in motion.items()}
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
                state = snapshot(obs)
                if done or state['meat'] or row['action']=='stop':
                    break
        np.savez_compressed(path/'frames.npz',frames=np.stack(frames),ticks=np.arange(len(rows))*4)
        end = 'meat' if state['meat'] else 'done' if done else 'stop' if row['action']=='stop' else 'budget'
        result = dict(seed=seed,ticks=tick+1,end=end,life=state['life'],air=state['air'],
                      actions=dict(Counter(r['action'] for r in rows)),resolution=128,
                      threshold=agent.cutoff,alpha=agent.rgb.alpha,standard_only=True,
                      supplied_animal=False,supplied_sword=True,flat=False,
                      meat={k:state[k] for k in MEAT_ITEMS if state[k]},
                      seen=sum(r['seen'] for r in rows),confirmed=sum(r['confirmed'] for r in rows),
                      attempts=[r['tick'] for r in rows if r['action']=='attempt'])
        (path/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',seed,end,tick+1,result['meat'],result['attempts'],flush=True)
    finally:
        env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=OLD+NEW)
    args = parser.parse_args()
    if args.worker:
        run(args.worker)
    else:
        guard()
        assert digest(CHECKPOINT)==json.loads((OUT.parent/'pilot_01/config.json').read_text())['sha256']
        reference = json.loads((HERE/'field_01/config.json').read_text())
        assert all(digest(HERE/p)==h for p,h in reference['files'].items())
        assert tuple(reference['seeds'])==OLD and LIMIT==reference['ticks']
        frozen = manifest()
        OUT.mkdir()
        (OUT/'config.json').write_text(json.dumps(dict(old=OLD,new=NEW,budget=LIMIT,files=frozen),indent=2))
        for seed in OLD+NEW:
            guard()
            assert manifest()==frozen
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
            guard()
            assert manifest()==frozen
            print('CLOSED',seed,flush=True)
