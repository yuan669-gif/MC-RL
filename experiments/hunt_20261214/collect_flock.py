"""Training scenes only. Paired RGB before/after, fixed player, free-moving sheep."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import numpy as np
from hunt_probe import HERE, guard, FOOD


def arena(seed, extra_blocks=(), resolution=64, custom_blocks=None, fixture_fill=False):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h, spaces
    from minerl.herobraine.hero.handlers.agent.action import Action

    class SceneCommand(Action):
        def __init__(self):
            super().__init__('scene_cmd', spaces.Box(low=0, high=255, shape=(512,), dtype=np.uint8))
        def xml_template(self):
            return '<ChatCommands/>'
        def from_universal(self,x):
            return self.space.no_op()
        def to_hero(self,x):
            cmd = bytes(x).split(b'\0',1)[0].decode('ascii')
            if not cmd:
                return ''
            allowed=('/tp','/summon','/gamerule') + (('/fill',) if fixture_fill else ())
            if cmd.split()[0] not in allowed:
                raise ValueError(cmd)
            return 'chat '+cmd

    class Scene(SurviveDayEnvSpec):
        def create_actionables(self):
            return super().create_actionables()+[SceneCommand()]
        def create_agent_start(self):
            return [h.AgentStartPlacement(x=.5,y=64.,z=.5,yaw=0.,pitch=20.)]
        def create_server_world_generators(self):
            return [h.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=(1000,5500,10000)[seed%3]),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            if custom_blocks is not None:
                return [h.DrawingDecorator(''.join(custom_blocks))]
            rng = np.random.default_rng(seed)
            draw = []
            for _ in range(95):
                x,z = rng.integers(-12,13,2)
                if x*x+z*z<14:
                    continue
                block = rng.choice(['yellow_flower','red_flower','tallgrass'])
                draw.append(f'<DrawBlock x="{x}" y="64" z="{z}" type="{block}"/>')
            for a in np.arange(0,360,60)+rng.uniform(-16,16,6):
                r = rng.uniform(4,10)
                x,z = round(math.cos(math.radians(a))*r),round(math.sin(math.radians(a))*r)
                draw.append(f'<DrawCuboid x1="{x}" y1="64" z1="{z}" x2="{x}" y2="68" z2="{z}" type="log" variant="birch"/>')
                draw.append(f'<DrawCuboid x1="{x-2}" y1="68" z1="{z-2}" x2="{x+2}" y2="69" z2="{z+2}" type="leaves"/>')
            z = int(rng.choice([-1,1]))*int(rng.integers(5,9))
            draw.append(f'<DrawCuboid x1="-5" y1="63" z1="{z-2}" x2="5" y2="63" z2="{z+2}" type="sand"/>')
            draw.append(f'<DrawCuboid x1="-4" y1="63" z1="{z-1}" x2="4" y2="63" z2="{z+1}" type="water"/>')
            draw.extend(extra_blocks)
            return [h.DrawingDecorator(''.join(draw))]
    return SurviveDayWrapper(Scene(seed,resolution=(resolution,resolution)).make(),
                             action_repeat=1,strip_reward=True)


def collect(out,seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    import mc_rl
    mc_rl.__path__.append(str(FOOD/'mc_rl'))
    from mc_rl.hunt_render_grounding import render_mask
    env = arena(seed)
    def step(cmd='',hit=0):
        a = env.action_space.no_op()
        if cmd:
            a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'),np.uint8)
        a['attack'] = hit
        obs,_,done,_ = env.step(a)
        if done:
            raise RuntimeError('scene ended')
        return obs['pov'].copy()
    def stable():
        return np.median(np.stack([step() for _ in range(9)])[-3:],axis=0).astype(np.uint8)
    rng = np.random.default_rng(seed)
    rows = []
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        stable()
        for i in range(12):
            yaw = i*30+rng.uniform(-10,10)
            d = rng.uniform(1.85,2.65)
            pitch = math.degrees(math.atan2(.94,d))+rng.uniform(-3,3)
            step(f'/tp @p 0.5 64 0.5 {yaw:.3f} {pitch:.3f}')
            before = stable()
            x,z = .5-math.sin(math.radians(yaw))*d,.5+math.cos(math.radians(yaw))*d
            step(f'/summon minecraft:sheep {x:.3f} 64 {z:.3f} '+ '{Tags:["flock"],Color:0b}')
            near = stable()
            frames = [(0,near)]
            for t in range(1,53):
                im = step(hit=int(t==1))
                if t%2==0:
                    frames.append((t,im))
            step('/tp @e[tag=flock] 0 -100 0')
            after = stable()
            rows.append((i,-1,before,np.zeros((64,64),np.uint8)))
            kept = 0
            for t,im in frames:
                mask,q = render_mask(before,im,after)
                if mask is None:
                    continue
                left,top,right,bottom = q['box']
                if top<12 or bottom>57 or q['background_changed_pixels']>550:
                    continue
                if t==0 and not (left<=34 and right>=30 and top<=35 and bottom>=28):
                    continue
                rows.append((i,t,im,mask))
                kept += 1
            print('PAIR',seed,i,'kept',kept,flush=True)
        pose,tick,pov,mask = map(np.stack,zip(*rows))
        np.savez_compressed(out/f'world_{seed}.npz',pose=pose,tick=tick,pov=pov,mask=mask)
        print('SAVED',seed,len(rows),'later frames',int((tick>=14).sum()),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seeds',type=int,nargs='+')
    p.add_argument('--worker',action='store_true')
    args = p.parse_args()
    out = HERE/'flock'
    out.mkdir(exist_ok=True)
    if args.worker:
        collect(out,args.seeds[0])
    else:
        for seed in args.seeds:
            if (out/f'world_{seed}.npz').exists():
                raise FileExistsError(seed)
            guard()
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,str(seed),'--worker'],check=True)
            guard()
            print('CLOSED',seed,flush=True)
