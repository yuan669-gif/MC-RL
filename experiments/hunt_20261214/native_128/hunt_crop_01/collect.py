"""RGB pairs on unmodified natural terrain. Scene commands for collection only."""
import sys,math,subprocess,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
from hunt_probe import guard
from resolution_pairs import difference
from survive_day.constants import EVAL_SEEDS
SPLIT={9510:'train',9511:'train',9512:'train',9513:'cal',9515:'test',9516:'cal',9517:'test'}
assert not set(SPLIT).intersection(EVAL_SEEDS)
KINDS=('wolf','chicken','sheep','pig')

def create(seed):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h, spaces
    from minerl.herobraine.hero.handlers.agent.action import Action
    require_java8()
    class Command(Action):
        def __init__(self):
            super().__init__('scene_cmd',spaces.Box(low=0,high=255,shape=(512,),dtype=np.uint8))
        def xml_template(self):
            return '<ChatCommands/>'
        def from_universal(self,x):
            return self.space.no_op()
        def to_hero(self,x):
            cmd=bytes(x).split(b'\0',1)[0].decode('ascii')
            if not cmd:return ''
            assert cmd.split()[0] in ('/tp','/summon')
            return 'chat '+cmd
    class Natural(SurviveDayEnvSpec):
        def create_actionables(self):
            return super().create_actionables()+[Command()]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=(1400,5700,9600)[seed%3]),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
    return SurviveDayWrapper(Natural(world_seed=seed,resolution=(128,128)).make(),action_repeat=1,strip_reward=True)

def worker(seed):
    from mc_rl.features import snapshot
    out=OUT/str(seed)
    out.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    env=create(seed)
    tick=0
    def step(cmd='',attack=0):
        nonlocal tick
        act=env.action_space.no_op()
        if cmd:act['scene_cmd'][:len(cmd)]=np.frombuffer(cmd.encode(),np.uint8)
        act['attack']=attack
        obs,_,done,_=env.step(act)
        tick+=1
        if done:raise RuntimeError('early stop')
        return obs
    def wait(n):
        for _ in range(n):obs=step()
        return obs['pov'].copy()
    frames=[];masks=[];labels=[];ids=[];times=[];neg=[]
    try:
        env.reset()
        wait(36)
        start=snapshot(step())
        x,y,z=[start[k] for k in 'xyz']
        print('spawn',seed,x,y,z,flush=True)
        with (out/'trace.jsonl').open('w',buffering=1) as trace:
            for i in range(12):
                yaw=float(rng.uniform(-180,180))
                dist=float(rng.uniform(*[(1.55,2.1),(2.2,2.6),(3.,4.6)][i%3]))
                pitch=math.degrees(math.atan2(1.14,dist))
                step(f'/tp @p {x:.3f} {y:.3f} {z:.3f} {yaw:.2f} {pitch:.2f}')
                wait(6)
                for sp in rng.permutation(KINDS):
                    if shutil.disk_usage('/mnt/c').free<7*2**30:raise RuntimeError('low disk')
                    angle=math.radians(yaw+(rng.uniform(-12,12) if i%3!=1 else 0))
                    a=x-dist*math.sin(angle); b=z+dist*math.cos(angle)
                    facing=yaw+float([180,90,0,180][i//3])+rng.uniform(-18,18)
                    tag='{Tags:["hc1"],Silent:1b,Rotation:[%.2ff,0f]'%facing
                    if sp=='sheep' and i%2:tag+=',Color:15b'
                    before=wait(3)
                    step(f'/summon minecraft:{sp} {a:.3f} {y+.06:.3f} {b:.3f} '+tag+'}')
                    clip=[wait(6)]
                    for t in range(1,14):
                        obs=step(attack=int(i%3==1 and t==1))
                        if t in (3,6,9,13):clip.append(obs['pov'].copy())
                    step('/tp @e[tag=hc1] 0 -100 0')
                    after=wait(5)
                    kept=0
                    for t,im in zip((0,3,6,9,13),clip):
                        m=difference(before,im,after)
                        yy,xx=np.where(m)
                        if not 32<=len(xx)<=6000:continue
                        w,h=np.ptp(xx)+1,np.ptp(yy)+1
                        if min(w,h)<5 or m.sum()<.2*w*h:continue
                        frames.append(im);masks.append(m);labels.append(sp);ids.append(i);times.append(t)
                        kept+=1
                    if kept:neg.append(before)
                    print(json.dumps(dict(tick=tick,pose=i,kind=str(sp),distance=dist,yaw=yaw,facing=facing,kept=kept,hit_attempt=i%3==1)),file=trace)
        if not frames:raise RuntimeError('empty')
        tmp=out/'pairs.tmp.npz'
        np.savez_compressed(tmp,pov=frames,mask=masks,species=labels,pose=ids,ticks=times,background=neg,seed=seed,split=SPLIT[seed])
        tmp.replace(out/'pairs.npz')
        print('SAVED',seed,Counter(labels),flush=True)
    finally:
        env.close()

if __name__=='__main__':
    if '--worker' in sys.argv:worker(int(sys.argv[-1]))
    else:
        for seed in SPLIT:
            if (OUT/str(seed)/'pairs.npz').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
