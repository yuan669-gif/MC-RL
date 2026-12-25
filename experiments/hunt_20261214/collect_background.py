"""Controlled training-only RGB renders with grass banks, birch, flowers and water."""
import argparse
import math
import shutil
import subprocess
import sys
from collections import Counter
import numpy as np
from hunt_probe import HERE, FOOD, guard
from collect_flock import arena

OUT = HERE/'background_02'
FIT = (8710,8711,8712)
CAL = (8720,8721)
FRESH = (8730,)


def banks(seed):
    rng = np.random.default_rng(seed+110)
    for sign in (-1,1):
        x = int(rng.integers(5,9))
        z = int(rng.integers(-4,4))
        for level in range(3):
            left,right = sorted([sign*(x+level*2),sign*(x+7)])
            yield (f'<DrawCuboid x1="{left}" y1="{64+level}" z1="{z-5+level}" '
                   f'x2="{right}" y2="{64+level}" z2="{z+6-level}" type="grass"/>')


def collect(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    import mc_rl
    mc_rl.__path__.append(str(FOOD/'mc_rl'))
    from mc_rl.hunt_render_grounding import render_mask
    rng = np.random.default_rng(seed)
    env = arena(seed,tuple(banks(seed)))
    rows = []
    def step(cmd=''):
        a = env.action_space.no_op()
        if cmd:
            a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'),np.uint8)
        obs,_,done,_ = env.step(a)
        if done:
            raise RuntimeError('scene ended')
        return obs['pov'].copy()
    def settle(n):
        frames = [step() for _ in range(n)]
        return np.median(np.stack(frames[-3:]),axis=0).astype(np.uint8)
    def pose(x,z,yaw,pitch):
        step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.2f} {pitch:.2f}')
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        settle(35)
        # All negatives precede the very first summon. Never use frames after
        # removal of a subject as empty training labels.
        for i in range(90):
            yaw = (i%30)*12+rng.uniform(-4,4)
            radius = (0.,1.2,2.25)[i//30]
            angle = math.radians(yaw+rng.uniform(-50,50))
            x,z = .5-math.sin(angle)*radius,.5+math.cos(angle)*radius
            pitch = rng.uniform(2,32)
            pose(x,z,yaw,pitch)
            im = settle(6)
            rows.append((i,'empty',im,np.zeros((64,64),np.uint8)))
        print('BACKGROUND',seed,len(rows),flush=True)
        count = 12 if seed in FIT else 30
        for j in range(count):
            animal = ('cow','pig','sheep')[j%3]
            yaw = (j*137+seed)%360
            angle = math.radians(yaw+rng.uniform(-32,32))
            dist = rng.uniform(2.,3.4) if (j//3)%2==0 else rng.uniform(3.5,6.5)
            pose(.5,.5,yaw,rng.uniform(4,24))
            before = settle(9)
            x,z = .5-math.sin(angle)*dist,.5+math.cos(angle)*dist
            tag = '{NoAI:1b,NoGravity:1b,Silent:1b,Tags:["paired"],Rotation:['+str(int(rng.integers(-180,180)))+'f,0f]}'
            step(f'/summon minecraft:{animal} {x:.3f} 64 {z:.3f} '+tag)
            im = settle(11)
            step('/tp @e[tag=paired] 0 -100 0')
            after = settle(10)
            mask,info = render_mask(before,im,after)
            if mask is None or info['background_changed_pixels']>480:
                continue
            y,x = np.nonzero(mask)
            if 13<=y.mean()<=46 and 11<=x.mean()<=53:
                rows.append((90+j,animal,im,mask))
        pose_id,kind,pov,mask = map(np.stack,zip(*rows))
        assert len(np.unique(pov[:90].reshape(90,-1),axis=0))>=80
        np.savez_compressed(OUT/f'world_{seed}.npz',pose=pose_id,kind=kind,pov=pov,mask=mask)
        print('SAVED',seed,dict(Counter(kind.tolist())),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seeds',type=int,nargs='+',choices=FIT+CAL+FRESH)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.worker:
        collect(args.seeds[0])
    else:
        for seed in args.seeds:
            guard()
            if (OUT/f'world_{seed}.npz').exists():
                raise FileExistsError(seed)
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,str(seed),'--worker'],check=True)
            guard()
            print('CLOSED',seed,flush=True)
