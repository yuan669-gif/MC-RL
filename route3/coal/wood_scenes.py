"""Optional local reproduction of missed cuts. Exclude from natural spawn rates."""
import argparse
import json
import random
import subprocess
import sys
import numpy as np
from return_home import HERE, Probe, guard, run, torch

SCENES={83:2038,149:1597,307:544,503:2589}

def scene_start(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import AgentStartPlacement
    with (HERE/'probe02'/str(seed)/'trace.jsonl').open() as stream:
        state=next(r['state'] for r in map(json.loads,stream) if r['tick']==SCENES[seed])
    assert not state['log']
    start={k:state[k] for k in ('x','y','z','pitch','yaw')}
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [AgentStartPlacement(**start)]
    return SurviveDayWrapper(Field(world_seed=seed,resolution=resolution).make(),
                             action_repeat=action_repeat,strip_reward=strip_reward,
                             max_episode_steps=24000)


class Scene(Probe):

    def early_exit(self,phase,t,s):
        if phase=='explore':return 'local_scene'
        return super().early_exit(phase,t,s)

    def advance(self,t,s,placed):
        if not t:assert not s['log'] and not s['wooden_pickaxe']
        phase=super().advance(t,s,placed)
        return phase if phase=='wood' and t<520 else 'end'

    def summary(self,t,s):
        return dict(super().summary(t,s),fixture='archived_tree_pose',official=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',default='scene01')
    p.add_argument('--seeds',nargs='+',type=int,choices=SCENES,default=list(SCENES))
    p.add_argument('--worker',type=int,choices=SCENES)
    a=p.parse_args()
    assert a.folder.isalnum() and a.folder.startswith('scene')
    out=HERE/a.folder
    out.mkdir(exist_ok=True)
    if a.worker:
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        return run(a.worker,Scene,out,scene_start)
    for seed in a.seeds:
        guard()
        if (out/str(seed)/'result.json').exists():continue
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--folder',a.folder,
                        '--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)

if __name__=='__main__':main()
