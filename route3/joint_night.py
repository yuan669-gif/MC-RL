"""Local route-3 candidate. Frozen checkpoint diagnostics, not a submission bundle."""
import argparse,sys,json,subprocess,random
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SKILLS=ROOT/'experiments/hunt_20261214'
sys.path[:0]=[str(SKILLS),str(ROOT/'route3')]
_saved=sys.argv[:]
try:
    from joint_mine import JointMine,run,guard,torch,write_json,EVAL_SEEDS
finally:
    sys.argv[:]=_saved
from day_chain import Observer
from final_bc_wood.tasks import TaskTracker,get_task
from night import Night
from survive_day.constants import DAY_COMPLETION_STEPS

class FullDay(JointMine):
    mode='dapg'
    use_dapg=True
    def __init__(self):
        super().__init__()
        self.night=Night(self.mode)
        self.night_entry=None

    def early_refuge(self,t,s):
        return False

    def advance(self,t,s,placed):
        if self.phase!='night':
            urgent=s['life']<=10 and s['air']>=300
            early=not urgent and self.early_refuge(t,s)
            if t<(12000 if self.phase=="mine" and getattr(self,"extended_return",False) else 11000) and not urgent and not early:
                phase=super().advance(t,s,placed)
                if phase!='end':return phase
            else:
                self.reason='low_health' if urgent else 'barren_ground' if early else 'shelter_deadline'
                self.events.append(dict(phase=self.phase,start=self.started,end=t,reason=self.reason))
            self.phase='night'
            self.started=t
            self.night_entry={k:s[k] for k in ('x','y','z','yaw','pitch','life','food','air',
                                                'hand','wooden_pickaxe','dirt','cobblestone','meat','sky')}
            self.left=0
            self.motion=None
            self.wood.queue.clear()
            self.night.lit='placed' in self.ms
            print('SHELTER_START',t,self.reason,flush=True)
        self.meal.update(t,s)
        return 'night' if t<24000 else 'end'

    def act(self,obs,env,t,s):
        if self.phase!='night':return super().act(obs,env,t,s)
        # Meals can interrupt any phase. Confirm a just-placed roof before switching.
        if not self.night.seal_request:
            meal=self.meal.interrupt(t,s,env.action_space.no_op())
            if meal:
                self.night.interrupt()
                self.night.observe(t,s)
                return meal
        return self.night.act(obs,env,t,s)

    def summary(self,t,s):
        return dict(super().summary(t,s),night=self.night.summary(),dapg=self.use_dapg,
                    night_entry=self.night_entry,diagnostic_version=2,
                    reached_day=bool(t>=DAY_COMPLETION_STEPS and s['life']>0 and s['alive']))

class Rules(FullDay):
    mode='rules'
    use_dapg=False

class BC(FullDay):
    mode='bc'
    use_dapg=False

class LocalAgent:
    """Use the official observation/env signature, including one action per game tick."""
    pov_size=128
    def __init__(self,controller=None):
        if controller is None:
            from wood_recovery import RecoveryDay
            controller=RecoveryDay
        self.controller=controller
        self.env=None
    def __call__(self,obs,env):
        if env is not self.env:
            if env.action_repeat!=1:raise ValueError('Use the official default action_repeat=1')
            self.env=env
            self.bot=self.controller()
            self.observer=Observer(obs)
            self.observer.tasks['explore']=TaskTracker(get_task('explore'))
            self.observer.tasks['explore'].start(self.observer.last,self.observer.mem)
            self.tick=0
        else:
            self.observer.step(obs,self.name,False,self.last)
        s=self.observer.last
        self.bot.advance(self.tick,s,'placed' in self.observer.all_ticks)
        self.last,self.name,_=self.bot.act(obs,env,self.tick,s)
        self.tick+=1
        return self.last

def launch():
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser(description='Frozen shelter ablation, serial maps only')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--rules',action='store_true')
    group.add_argument('--bc',action='store_true')
    parser.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    parser.add_argument('--all',action='store_true')
    opts=parser.parse_args()
    cls=Rules if opts.rules else BC if opts.bc else FullDay
    folder=ROOT/'route3'/('day_'+cls.mode+'02')
    folder.mkdir(exist_ok=True)
    if opts.worker is not None:
        # Same agent randomness in all arms, independent of the world seed.
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        run(opts.worker,cls,folder)
        return
    seeds=EVAL_SEEDS if opts.all else (11,)
    rows=[]
    for seed in seeds:
        d=folder/str(seed)
        if not (d/'result.json').exists():
            guard()
            print('START',seed,flush=True)
            args=['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)]
            if cls!=FullDay:args.append('--'+cls.mode)
            subprocess.run(args,check=True)
            guard()
            print('CLOSED',seed,flush=True)
        result=json.loads((d/'result.json').read_text())
        assert result['diagnostic_version']==2 and result['night']['mode']==cls.mode
        rows.append({k:result[k] for k in ('seed','ticks','reached_day','marks','night','night_entry','dapg','times')})
        write_json(folder/'summary.json',rows)
if __name__=='__main__':launch()
