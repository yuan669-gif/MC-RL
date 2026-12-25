"""Native 128 RGB pairs and short moving-sheep sequences in isolated scenes."""
import argparse
from collections import Counter
import math
import shutil
import subprocess
import sys
import numpy as np
from hunt_probe import HERE,guard
from collect_flock import arena
from collect_resolution import scenery
from resolution_pairs import difference

ROOT128 = HERE/'native_128'
FIT = (9010,9011,9012)
CAL = (9020,)
TEST = (9030,9031)


def terrain(seed):
    # Preserve a clear central sight line out to eight blocks, vary the perimeter.
    for block in scenery(seed):
        if seed in (9010,9012,9020,9030):
            block = block.replace('variant="oak"','variant="birch"')
        yield block
    if seed in (9010,9020,9031):
        yield '<DrawCuboid x1="-6" y1="63" z1="9" x2="6" y2="63" z2="14" type="sand"/>'
        yield '<DrawCuboid x1="-5" y1="63" z1="10" x2="5" y2="63" z2="13" type="water"/>'
    rng = np.random.default_rng(seed+77)
    for sign in (-1,1):
        for z in range(-6,7):
            if rng.random()<.53:
                h = int(rng.integers(64,68))
                x = sign*9
                yield f'<DrawCuboid x1="{x}" y1="64" z1="{z}" x2="{x}" y2="{h}" z2="{z}" type="dirt"/>'


def collect(seed):
    from survive_day.survive_specs import require_java8
    require_java8()
    rng = np.random.default_rng(seed)
    env = arena(seed,resolution=128,custom_blocks=tuple(terrain(seed)))
    def step(cmd='',hit=0):
        action = env.action_space.no_op()
        if cmd:
            action['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'),np.uint8)
        action['attack'] = hit
        obs,_,done,_ = env.step(action)
        assert not done and obs['pov'].shape==(128,128,3)
        return obs['pov'].copy()
    def settled(n):
        return np.median(np.stack([step() for _ in range(n)])[-3:],axis=0).astype(np.uint8)
    rows = []
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        settled(35)
        for j in range(80):
            wall = j<44
            sign = 1 if j%2==0 else -1
            x = .5+sign*rng.uniform(6.3,8.05) if wall else .5
            z = rng.uniform(-4.5,4.5) if wall else .5
            yaw = -sign*90+rng.uniform(-48,48) if wall else j*10+rng.uniform(-5,5)
            pitch = rng.uniform(-10,35) if wall else rng.uniform(0,26)
            step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.3f} {pitch:.3f}')
            rows.append(('empty','wall' if wall else 'open',j,-1,settled(7),np.zeros((128,128),bool)))
        print('NEGATIVES',seed,len(rows),flush=True)
        for j in range(74):
            moving = j>=66
            animal = ('cow','pig','sheep')[j%3] if j<54 else 'sheep'
            near = j>=54 or (j//3)%2==0
            yaw = (137*j+seed)%360
            offset = rng.uniform(-35,35) if not moving else 0.
            d = rng.uniform(1.85,2.6) if moving else rng.uniform(2.,3.6) if near else rng.uniform(5.2,8.)
            pitch = math.degrees(math.atan2(.94,d)) if moving else rng.uniform(3,23)
            angle = math.radians(yaw+offset)
            x,z = .5-math.sin(angle)*d,.5+math.cos(angle)*d
            step(f'/tp @p 0.5 64 0.5 {yaw:.3f} {pitch:.3f}')
            before = settled(9)
            tag = '{Tags:["pair"],Color:0b}' if moving else (
                '{NoAI:1b,NoGravity:1b,Silent:1b,Color:0b,Tags:["pair"],Rotation:['+
                str(int(rng.integers(-180,180)))+'f,0f]}')
            step(f'/summon minecraft:{animal} {x:.3f} 64 {z:.3f} '+tag)
            frames = [(0,settled(11))]
            if moving:
                for tick in range(1,49):
                    image = step(hit=int(tick==1))
                    if tick%3==0:
                        frames.append((tick,image))
            step('/tp @e[tag=pair] 0 -100 0')
            after = settled(10)
            for tick,image in frames:
                mask = difference(before,image,after)
                if mask.sum()<10 or mask.sum()>3200:
                    continue
                if moving:
                    # Reject candidate shadows lacking visible wool or red tint.
                    r,g,b = image.astype(np.int16).transpose(2,0,1)
                    wool = (np.ptp(image,axis=2)<26)&(image.min(2)>80)
                    red = (r>115)&(r>1.35*g)&(r>1.25*b)&(g>40)&(abs(g-b)<35)
                    mask &= wool | (red & (tick<=12))
                    if mask.sum()<10:
                        continue
                group = ('red_phase' if 0<tick<=12 else 'moving' if tick else
                         'near' if near else 'far')
                rows.append((animal,group,j,tick,image,mask))
            if j in (26,53,65):
                print('STATIC',seed,j+1,len(rows),flush=True)
        species,group,pose,tick,pov,mask = map(np.stack,zip(*rows))
        assert (mask.any((1,2))==(species!='empty')).all()
        assert np.unique(pov[:80].reshape(80,-1),axis=0).shape[0]>=72
        np.savez_compressed(ROOT128/f'{seed}.npz',species=species,group=group,
                            pose=pose,tick=tick,pov=pov,mask=mask)
        print('SAVED',seed,len(rows),dict(Counter(group.tolist())),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker',type=int,choices=FIT+CAL+TEST)
    args = p.parse_args()
    ROOT128.mkdir(exist_ok=True)
    if args.worker:
        collect(args.worker)
    else:
        for seed in FIT+CAL+TEST:
            if (ROOT128/f'{seed}.npz').exists():
                continue
            guard()
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
