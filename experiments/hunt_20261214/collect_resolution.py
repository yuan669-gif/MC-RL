"""Controlled paired native-resolution renders, isolated from course evaluation."""
import argparse
import math
import shutil
import subprocess
import sys
import time
import numpy as np
from hunt_probe import HERE, guard
from collect_flock import arena

OUT = HERE/'resolution_01'
SEEDS = (8910,8911)


def scenery(seed):
    rng = np.random.default_rng(seed)
    for i in range(95):
        x,z = rng.integers(-14,15,2)
        if x*x+z*z>16:
            kind = rng.choice(['yellow_flower','red_flower','tallgrass'])
            yield f'<DrawBlock x="{x}" y="64" z="{z}" type="{kind}"/>'
    for a in np.arange(0,360,24)+rng.uniform(-8,8,15):
        r = rng.uniform(9,14)
        x,z = round(math.cos(math.radians(a))*r),round(math.sin(math.radians(a))*r)
        wood = 'birch' if seed==8910 else 'oak'
        yield f'<DrawCuboid x1="{x}" y1="64" z1="{z}" x2="{x}" y2="68" z2="{z}" type="log" variant="{wood}"/>'
        yield f'<DrawCuboid x1="{x-3}" y1="68" z1="{z-3}" x2="{x+3}" y2="70" z2="{z+3}" type="leaves"/>'
    for sign in (-1,1):
        for j in range(3):
            left,right = sorted([sign*(9+j),sign*14])
            yield (f'<DrawCuboid x1="{left}" y1="64" z1="-6" x2="{right}" y2="{64+j}" z2="6" type="dirt"/>')
            yield (f'<DrawCuboid x1="{left}" y1="{65+j}" z1="-6" x2="{right}" y2="{65+j}" z2="6" type="grass"/>')
    if seed==8910:
        yield '<DrawCuboid x1="-6" y1="63" z1="9" x2="6" y2="63" z2="14" type="sand"/>'
        yield '<DrawCuboid x1="-5" y1="63" z1="10" x2="5" y2="63" z2="13" type="water"/>'


def collect(seed,size):
    from survive_day.survive_specs import require_java8
    require_java8()
    env = arena(seed,resolution=size,custom_blocks=tuple(scenery(seed)))
    rng = np.random.default_rng(seed)
    steps = 0
    def step(cmd=''):
        nonlocal steps
        a = env.action_space.no_op()
        if cmd:
            a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'),np.uint8)
        obs,_,done,_ = env.step(a)
        steps += 1
        assert not done and obs['pov'].shape==(size,size,3)
        return obs['pov'].copy()
    def settle(n):
        frames = [step() for _ in range(n)]
        return np.median(np.stack(frames[-3:]),axis=0).astype(np.uint8)
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        settle(35)
        started = time.monotonic()
        rows,empty = [],[]
        # No animals have been placed for this entire negative set.
        for j in range(36):
            sign = 1 if j%2==0 else -1
            if j<12:
                x,z = .5+sign*rng.uniform(6.6,8.1),rng.uniform(-4,4)
                yaw,pitch = -sign*90+rng.uniform(-36,36),rng.uniform(-8,32)
            else:
                x,z = .5,.5
                yaw,pitch = j*15+rng.uniform(-6,6),rng.uniform(1,28)
            step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.3f} {pitch:.3f}')
            empty.append(settle(7))
        # Identical camera, species, range and rotation schedule at both sizes.
        for j in range(36):
            animal = ('cow','pig','sheep')[j%3]
            yaw = (j*137+seed)%360
            offset = rng.uniform(-34,34)
            pitch = rng.uniform(4,19)
            angle = math.radians(yaw+offset)
            distance = rng.uniform(2.2,3.6) if (j//3)%3==0 else rng.uniform(5.2,8.0)
            x,z = .5-math.sin(angle)*distance,.5+math.cos(angle)*distance
            rot = int(rng.integers(-180,180))
            step(f'/tp @p 0.5 64 0.5 {yaw:.3f} {pitch:.3f}')
            before = settle(9)
            tag = '{NoAI:1b,NoGravity:1b,Silent:1b,Color:0b,Tags:["pair"],Rotation:['+str(rot)+'f,0f]}'
            step(f'/summon minecraft:{animal} {x:.3f} 64 {z:.3f} '+tag)
            image = settle(11)
            step('/tp @e[tag=pair] 0 -100 0')
            after = settle(10)
            rows.append((animal,[yaw,offset,pitch,distance,rot],before,image,after))
            if j%12==11:
                print('RENDER',seed,size,j+1,flush=True)
        elapsed = time.monotonic()-started
        species,pose,before,images,after = map(np.stack,zip(*rows))
        np.savez_compressed(OUT/f'{seed}_{size}.npz',species=species,pose=pose,
            before=before,images=images,after=after,empty=np.stack(empty),
            seconds=elapsed,steps=steps-37)
        print('SAVED',seed,size,images.shape,round(elapsed,2),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',nargs=2,type=int)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.worker:
        collect(*args.worker)
    else:
        for order,seed in enumerate(SEEDS):
            for size in ((64,128) if not order else (128,64)):
                if (OUT/f'{seed}_{size}.npz').exists():
                    continue
                guard()
                print('START',seed,size,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
                subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed),str(size)],check=True)
                guard()
                print('CLOSED',seed,size,flush=True)
