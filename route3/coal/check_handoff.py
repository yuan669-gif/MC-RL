"""Same-pose short diagnostics; never use fixtures for the course evaluation."""
import argparse
import json
import random
import subprocess
import sys
import numpy as np
from return_home import HERE, RecoveryDay, run, guard, torch

SOURCES={23:'refuge01',211:'full01',401:'full01'}
EDGE=False


def fixed(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import AgentStartPlacement
    with (HERE/SOURCES[seed]/str(seed)/'trace.jsonl').open() as f:
        if EDGE:
            initial=next(r['state'] for line in f if (r:=json.loads(line))['macro']=='recognize_crown')
        else:
            initial=json.loads(next(f))['state']
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [AgentStartPlacement(**{k:initial[k] for k in ('x','y','z','pitch','yaw')})]
    env=Field(world_seed=seed,resolution=resolution).make()
    return SurviveDayWrapper(env,action_repeat=action_repeat,strip_reward=strip_reward,
                             max_episode_steps=24000)


class Handoff(RecoveryDay):
    def advance(self,t,s,placed):
        if EDGE and t==0:
            # Start from the observed overhang, after two failed depth probes.
            # Recreate only the controller's handoff, never feed it a route.
            self.feet.checked_spawn=True
            self.feet.origin_y=s['y']
            self.feet.return_pitch=0
            self.feet.x,self.feet.z=s['x'],s['z']
            self.feet.recover_crown(s,t)
            self.phase='wood'
            self.events.append(dict(phase='explore',start=0,end=0,reason='fixture'))
        if EDGE and t>=1550:return 'end'
        phase=super().advance(t,s,placed)
        if phase=='night' and t>=2400:return 'end'
        if phase in ('hunt','mine') or t>=4200:return 'end'
        return phase

    def summary(self,t,s):
        return dict(super().summary(t,s),official=False,fixture='crown_edge' if EDGE else 'replayed_spawn')


def main():
    global EDGE
    p=argparse.ArgumentParser()
    p.add_argument('--folder',required=True)
    p.add_argument('--worker',type=int,choices=SOURCES)
    p.add_argument('--seeds',nargs='+',type=int,choices=SOURCES,default=list(SOURCES))
    p.add_argument('--source23',choices=('refuge01','refuge03'),default='refuge01')
    p.add_argument('--edge',action='store_true')
    args=p.parse_args()
    SOURCES[23]=args.source23
    if args.edge:
        if (args.worker is not None and args.worker!=211) or (args.worker is None and args.seeds!=[211]):
            p.error('Only the 211 crown has a captured edge pose')
        EDGE=True
        SOURCES[211]='handoff02'
    if not args.folder.isalnum() or not args.folder.startswith('handoff'):
        p.error('use a new handoff folder')
    out=HERE/args.folder
    out.mkdir(exist_ok=True)
    if args.worker is not None:
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        run(args.worker,Handoff,out,fixed)
        return
    for seed in args.seeds:
        guard()
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',
                        str(seed),'--folder',args.folder,'--source23',args.source23]+
                       (['--edge'] if EDGE else []),check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':main()
