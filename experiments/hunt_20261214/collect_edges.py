"""Training fixtures only. Known empty scenes and matched ledge / level RGB."""
import argparse
from collections import Counter
import math
import shutil
import subprocess
import sys
import numpy as np
from hunt_probe import HERE,guard
from collect_flock import arena

OUT = HERE/'native_128/edges_01'
FIT = (9210,9211,9212)
CAL = (9220,)
TEST = (9230,9231)


def layout(seed):
    rng = np.random.default_rng(seed)
    blocks = []
    def box(x,y,z,X,Y,Z,kind,variant=''):
        attr = f' variant="{variant}"' if variant else ''
        blocks.append(f'<DrawCuboid x1="{x}" y1="{y}" z1="{z}" x2="{X}" y2="{Y}" z2="{Z}" type="{kind}"{attr}/>')
    # Two 9-block lanes with identical approach material. Vary pit width,
    # depth, wall composition, side, illumination and the far horizon.
    side = 1 if seed%2 else -1
    lip = int(rng.integers(5,9))
    depth = int(rng.integers(6,15))
    width = int(rng.integers(3,5))
    length = int(rng.integers(4,9))
    floor = ('grass','stone','dirt')[seed%3]
    box(-11,47,0,11,62,18,'stone')
    box(-11,63,0,11,63,18,floor)
    for x in range(-11,12):
        h = int(rng.integers(1,7))
        box(x,64,17,x,63+h,18,'stone' if x%4 else 'dirt')
        box(x,64+h,17,x,64+h,18,'grass')
        if x%3==0:
            box(x,63-int(rng.integers(1,4)),lip,x,62,lip+length,'dirt')
    # Ensure the surface was not changed by the dirt strata.
    box(-11,63,0,11,63,18,floor)
    center = side*5
    box(center-width,64-depth,lip,center+width,63,lip+length,'air')
    for z in range(-10,10):
        h = int(rng.integers(4,11))
        box(14,64,z,17,63+h,z,'stone')
        if rng.random()<.55:
            box(13,64,z,13,64+int(rng.integers(0,5)),z,'stone')
        for j in range(5):
            x = -14-2*j
            h = 1+j+int(rng.integers(0,3))
            box(x-1,64,z,x,63+h,z,'dirt' if j<3 or z%3 else 'stone')
            box(x-1,64+h,z,x,64+h,z,'grass')
    for x in (-9,-5,0,5,9):
        z = -10-int(rng.integers(0,3))
        box(x,64,z,x,69,z,'log','birch')
        box(x-2,68,z-2,x+2,70,z+2,'leaves')
        box(x,64,-6,x,64,-6,'red_flower','pink_tulip')
    for x in range(-10,11):
        for z in (-8,-7,-5,-4):
            if rng.random()<.45:
                k = rng.choice(['red_flower','yellow_flower','tallgrass'])
                box(x,64,z,x,64,z,k,'pink_tulip' if k=='red_flower' else '')
    poses = []
    for j in range(40):
        dz = rng.uniform(.55,2.85)
        offset = rng.uniform(-1.2,1.2)
        yaw,pitch = rng.uniform(-22,22),rng.uniform(4,34)
        for sign,band in ((side,'drop'),(-side,'level')):
            poses.append((band,sign*5+.5+offset,lip-dz,yaw,pitch,dz))
    for j in range(24):
        x = rng.choice([-9,-5,0,5,9])+.5
        yaw = 180+rng.uniform(-36,36)
        poses.append(('flower',x+rng.uniform(-.5,.5),-5.5+rng.uniform(.7,3.6),yaw,rng.uniform(5,44),-1))
        poses.append(('birch',x+rng.uniform(-.8,.8),-8.45+rng.uniform(.1,1.8),yaw,rng.uniform(-24,26),-1))
        sx,sz = rng.uniform(9.6,12.3),rng.uniform(-7,7)
        if lip <= sz < lip+length+1 and sx < center+width+1:
            sx = center+width+1.5
        poses.append(('stone',sx,sz,-90+rng.uniform(-45,45),rng.uniform(-45,32),-1))
        poses.append(('hill',rng.uniform(-10,-1),rng.uniform(-6,4),90+rng.uniform(-35,35),rng.uniform(-20,23),-1))
    return blocks,poses


def collect(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    blocks,poses = layout(seed)
    env = arena(seed,custom_blocks=blocks,resolution=128)
    def step(cmd=''):
        action = env.action_space.no_op()
        if cmd:
            action['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'),np.uint8)
        obs,_,done,_ = env.step(action)
        assert not done
        return obs
    frames = []
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        for _ in range(32):
            step()
        for i,(band,x,z,yaw,pitch,dz) in enumerate(poses):
            step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.3f} {pitch:.3f}')
            for _ in range(6):
                obs = step()
            pos = obs['location_stats']
            assert abs(float(pos['ypos'])-64)<.15 and abs(float(pos['xpos'])-x)<.1 and abs(float(pos['zpos'])-z)<.1, (i,pos)
            assert abs(float(pos['pitch'])-pitch)<.2 and abs((float(pos['yaw'])-yaw+180)%360-180)<.2
            frames.append(obs['pov'].copy())
            if i in (9,79):
                print('CAPTURE',seed,i+1,flush=True)
        images = np.stack(frames)
        assert images.shape==(len(poses),128,128,3)
        assert len(set(im.tobytes() for im in frames))==len(poses)
        np.savez_compressed(OUT/f'{seed}.npz',pov=images,band=np.array([p[0] for p in poses]),
                            poses=np.array([p[1:] for p in poses]),seed=seed)
        print('SAVED',seed,dict(Counter(p[0] for p in poses)),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=FIT+CAL+TEST)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.worker:
        collect(args.worker)
    else:
        for seed in FIT+CAL+TEST:
            guard()
            if (OUT/f'{seed}.npz').exists():
                print('EXISTS',seed,flush=True)
                continue
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
