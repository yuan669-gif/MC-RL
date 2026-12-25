"""Serial diagnostic. Free-moving animals and a starting sword, never scored as course runs."""
import argparse
import json
import os
import subprocess
import sys
from run_open_scan import HERE,guard,files

CASES={79210+i:(kind,'open' if i<4 else 'corner')
       for i,kind in enumerate(['Pig','Cow','Sheep','Chicken']*2)}
CAP=600


def worker(seed,out):
    import random
    import numpy as np
    from open_scan import controller
    from joint_day import run,require_java8,EVAL_SEEDS
    from joint_night import torch
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    assert not set(CASES).intersection(EVAL_SEEDS)
    assert files()==json.loads((out/'config.json').read_text())['files']
    require_java8()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    kind,layout=CASES[seed]

    class Arena(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),
                    h.AgentStartPlacement(x=.5,y=64.,z=.5,yaw=0.,pitch=8.)]
        def create_server_world_generators(self):
            return [h.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            wall=''
            x,z=1,5
            if layout=='corner':
                wall='<DrawCuboid x1="-2" y1="64" z1="3" x2="3" y2="66" z2="3" type="dirt"/>'
                x,z=-5,2
            return [h.DrawingDecorator(wall+f'<DrawEntity x="{x}" y="64" z="{z}" type="{kind}"/>')]

    def make(seed,action_repeat,strip_reward,resolution):
        return SurviveDayWrapper(Arena(seed,resolution=resolution).make(),
            action_repeat=action_repeat,strip_reward=strip_reward,max_episode_steps=CAP+10)

    class Trial(controller()):
        def advance(self,t,s,placed):
            if t==0:
                assert s['wooden_sword'] and not s['meat']
                self.home=(s['x'],s['z'])
                self.phase='hunt'
                self.started=0
                self.motion=None
            return 'end' if s['meat'] or t>=CAP else 'hunt'
        def act(self,obs,env,t,s):
            action,name,row=super().act(obs,env,t,s)
            return action,name,dict(row or {},sent_camera=action.get('camera',[0,0]),
                                    sent_attack=bool(action.get('attack')),
                                    sent_forward=bool(action.get('forward')))
        def summary(self,t,s):
            return dict(fixture=layout,animal=kind,hunt_line=vars(self.line),
                        turns=self.paths['hunt'].events,terrain=dict(self.terrain_counts))
    run(seed,Trial,out,make)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',required=True)
    ap.add_argument('--case',type=int,choices=CASES)
    args=ap.parse_args()
    assert args.batch.isalnum() and args.batch.startswith('arena')
    out=HERE/args.batch
    if args.case is not None:
        worker(args.case,out)
        return
    guard()
    out.mkdir()
    (out/'config.json').write_text(json.dumps(dict(files=files(),cases=CASES,ticks=CAP),indent=2))
    for seed in CASES:
        guard()
        print('START',seed,flush=True)
        with (out/f'{seed}.log').open('xb') as f:
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,
                            '--batch',args.batch,'--case',str(seed)],check=True,
                           stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                    LP_NUM_THREADS='2',MKL_NUM_THREADS='1'))
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':main()
