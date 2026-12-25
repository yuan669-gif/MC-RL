"""Non-course controlled empty maps. No animals, no test-map frames."""
import sys, subprocess, json, shutil, math
import numpy as np
from collect_hunt04 import OUT, arena, guard, require_java8, EVAL_SEEDS
ROOT=OUT/'hard_v1'
SPLIT={9940:'train',9941:'train',9942:'cal',9943:'test'}
assert not set(SPLIT).intersection(EVAL_SEEDS)

def blocks(rng):
    def box(x,y,z,u,v,w,b,extra=''):
        return f'<DrawCuboid x1="{x}" y1="{y}" z1="{z}" x2="{u}" y2="{v}" z2="{w}" type="{b}" {extra}/>'
    for x in (-5,0,5):
        h=rng.integers(68,71)
        yield box(x,64,6,x,h,6,'log','variant="birch"')
        yield box(x-2,h,4,x+2,h+1,8,'leaves')
    for x in range(12,23):
        yield box(x,64,6,x,rng.integers(65,68),7,'dirt')
    for x in range(27,40):
        for i in range(3):
            yield box(x,64,6+i*2,x,64+i,7+i*2,'grass')
            if rng.random()<.65:yield box(x,65+i,7+i*2,x,65+i,7+i*2,'tallgrass')
    for z in range(-9,10):
        yield box(40,64,z,43,rng.integers(64,66),z,'grass')

def worker(seed):
    require_java8()
    rng=np.random.default_rng(seed)
    path=ROOT/str(seed)
    path.mkdir(exist_ok=True)
    env=arena(seed,resolution=128,custom_blocks=list(blocks(rng)))
    def step(cmd=''):
        a=env.action_space.no_op()
        if cmd:a['scene_cmd'][:len(cmd)]=np.frombuffer(cmd.encode(),np.uint8)
        o,_,end,_=env.step(a)
        if end:raise RuntimeError('early termination')
        return o['pov'].copy()
    frames=[]
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        for _ in range(30):step()
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for k in ('birch','dirt','grass','sky'):
                for i in range(48):
                    if i%12==0:
                        if shutil.disk_usage('/mnt/c').free<7*2**30:raise RuntimeError('disk')
                    d=rng.uniform(.47,1.5) if i%3 else rng.uniform(1.6,3.6)
                    yaw=rng.uniform(-27,27)
                    x=dict(birch=.5,dirt=17.5,grass=33.5,sky=49.)[k]+rng.uniform(-.44,.44)
                    z=6-d
                    pitch=rng.uniform(-12,38)
                    if k=='grass':pitch=rng.uniform(1,43)
                    if k=='sky':
                        yaw=90+rng.uniform(-26,26)
                        pitch=rng.uniform(-35,10)
                        z=rng.uniform(-4,4)
                    step(f'/tp @p {x:.3f} 64 {z:.3f} {yaw:.2f} {pitch:.2f}')
                    for _ in range(5):im=step()
                    frames.append(im)
                    print(json.dumps(dict(tick=len(frames)*6,group=k,seed=seed,split=SPLIT[seed],
                                          x=x,z=z,yaw=yaw,pitch=pitch)),file=f)
        np.savez_compressed(path/'empty.npz',frames=frames)
    finally:env.close()

if __name__=='__main__':
    if '--worker' in sys.argv:
        seed=int(sys.argv[-1])
        assert seed in SPLIT
        worker(seed)
    else:
        ROOT.mkdir(exist_ok=True)
        for seed in SPLIT:
            if (ROOT/str(seed)/'empty.npz').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
