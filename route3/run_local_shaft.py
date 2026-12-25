"""Serial in-game mechanics diagnostic with a supplied pick. No map lookup."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from run_open_scan import HERE, guard


def field(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import SimpleInventoryAgentStart,AgentStartPlacement
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            start=[SimpleInventoryAgentStart([dict(type='wooden_pickaxe',quantity=1),
                                              dict(type='stick',quantity=1)])]
            if args.logs:start=[SimpleInventoryAgentStart([dict(type='log',quantity=args.logs)])]
            if args.replay:
                pose=json.loads((HERE/args.replay/str(seed)/'result.json').read_text())['spawn']
                start.append(AgentStartPlacement(**dict(zip(('x','y','z','yaw','pitch'),pose))))
            return start
    return SurviveDayWrapper(Field(seed,resolution=resolution).make(),
                             action_repeat=action_repeat,strip_reward=strip_reward)


def play(seed,out):
    from open_scan import controller
    from joint_night import torch,run
    torch.set_num_threads(1)
    class Probe(controller()):
        def advance(self,t,s,placed):
            if args.logs:
                if t==0:
                    assert s['log']==args.logs and not s['wooden_pickaxe']
                    self.phase=self.wood.phase='craft'
                    self.events=[dict(phase=k,start=0,end=0,reason='fixture') for k in ('explore','wood')]
                    self.limits.update(hunt=0,eat=0)
                if self.phase=='mine' and t-self.mine_start>=1900:
                    self.reason='fixture_mine_limit'
                phase=super().advance(t,s,placed)
                if t>=3000 or (phase=='night' and self.night.stay is not None):return 'end'
                return phase
            if t==0:
                assert s['wooden_pickaxe']==1 and not s['coal']
                self.phase='mine'
                self.mine_start=self.started=0
            if t>=1500:
                self.reason='time_limit'
                return 'end'
            phase=super().advance(t,s,placed)
            return 'end' if phase=='night' else phase

        def act(self,obs,env,t,s):
            if args.logs and t==0:self.wood._env=env
            a,name,row=super().act(obs,env,t,s)
            if self.phase!='mine':return a,name,row
            return a,name,dict(row or {},attack=int(a.get('attack',0)),sneak=int(a.get('sneak',0)),
                               side=self.shaft.side,mode=self.shaft.mode,level=self.shaft.depth)

        def summary(self,t,s):
            return dict(super().summary(t,s),fixture=f'{args.logs}_logs' if args.logs else 'one_pick_one_stick',official=False)
    run(seed,Probe,out,field)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('batch')
    p.add_argument('seeds',nargs='+',type=int)
    p.add_argument('--job',action='store_true')
    p.add_argument('--replay')
    p.add_argument('--logs',type=int,choices=(3,4))
    args=p.parse_args()
    assert args.batch.startswith('shaft') and args.batch.isalnum()
    assert not args.replay or args.replay.isalnum()
    out=HERE/args.batch
    if args.job:
        play(args.seeds[0],out)
    else:
        out.mkdir()
        files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()
               for n in ('local_shaft.py','home_shaft.py','run_local_shaft.py')}
        (out/'config.json').write_text(json.dumps(dict(vars(args),files=files),indent=2))
        for seed in args.seeds:
            guard()
            print('START',seed,flush=True)
            cmd=['xvfb-run','-a',sys.executable,'-B','-u',__file__,args.batch,str(seed),'--job']
            if args.replay:cmd+=['--replay',args.replay]
            if args.logs:cmd+=['--logs',str(args.logs)]
            subprocess.run(cmd,check=True,env=dict(os.environ,OMP_NUM_THREADS='1',LP_NUM_THREADS='2'))
            guard()
            print('CLOSED',seed,flush=True)
