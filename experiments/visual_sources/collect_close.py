"""Controlled, offline MineRL renders. No training or evaluated episode uses scene commands."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import cv2

HERE=Path(__file__).resolve().parent
H=HERE.parent/'hunt_20261214'
sys.path.insert(0,str(H))
from collect_hunt04 import arena,guard,HEIGHT,require_java8,difference_mask,pose_for
from survive_day.constants import EVAL_SEEDS

SEEDS=tuple(range(58420,58430))
SPLIT={s:'train' if i<7 else 'val' if i==7 else 'test' for i,s in enumerate(SEEDS)}
assert not set(SEEDS).intersection(EVAL_SEEDS)
OUT=HERE/'close01'
BLOCKS=('lava','pumpkin','coal_ore')
ANIMALS=('cow','pig','sheep','chicken')


def fixture(seed):
    rng=np.random.default_rng(seed)
    draws=[]
    def cub(a,b,c,d,e,f,k):
        draws.append(f'<DrawCuboid x1="{a}" y1="{b}" z1="{c}" x2="{d}" y2="{e}" z2="{f}" type="{k}"/>')
    def block(x,y,z,k):
        draws.append(f'<DrawBlock x="{x}" y="{y}" z="{z}" type="{k}"/>')
    # Four isolated pads. Ground level is y=64. Keep all liquids contained.
    for x in (-24,0,24):
        for i in range(17):
            a,b=rng.integers(-10,11,2)
            if a*a+b*b<39:continue
            if i%4:
                block(x+a,64,b,rng.choice(['yellow_flower','tallgrass','red_flower']))
            else:
                cub(x+a,64,b,x+a,68,b,'log')
                cub(x+a-1,68,b-1,x+a+1,69,b+1,'leaves')
    cub(-30,63,-6,-18,63,6,['stone','sand','dirt','grass','gravel'][seed%5])
    cub(-27,63,-3,-21,63,3,'stone')
    cub(19,63,-5,29,63,5,['grass','dirt','grass','sand'][seed%4])
    cub(-5,63,4,5,63,7,'water')
    cub(-6,63,18,6,63,28,'stone')
    cub(-6,64,25,6,69,27,'stone')
    cub(-6,64,18,-6,69,25,'stone')
    cub(6,64,18,6,69,25,'stone')
    cub(-6,69,18 if seed%3 else 22,6,69,26,'stone')
    if seed%3==1:block(3,64,24,'torch')
    for _ in range(15):
        x=int(rng.integers(-5,6))
        if abs(x)>1:block(x,int(rng.integers(64,69)),25,rng.choice(['dirt','gravel','cobblestone']))
    return draws


def locate(marker,real,kind):
    # The same pose with magenta wool gives a visible surface mask without using a model.
    r,g,b=marker.astype('i2').transpose(2,0,1)
    mask=(r>g+12)&(b>g+10)&(r>28)&(b>26)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
    if n<2:return None
    mask=labels==(1+np.argmax(stats[1:,4]))
    if kind=='lava':
        # Fluids render slightly below a solid block. Retain only visible hot pixels
        # adjacent to the reference surface, even when a flower is in the distance.
        r,g,b=real.astype('i2').transpose(2,0,1)
        support=cv2.dilate(mask.astype('uint8'),np.ones((7,7),np.uint8))>0
        mask=support&(r>135)&(r>g+8)&(g>b+12)
    y,x=np.where(mask)
    if len(x)<55:return None
    a,t,u,v=map(int,(x.min(),y.min(),x.max()+1,y.max()+1))
    if len(x)<.32*(u-a)*(v-t) or min(u-a,v-t)<6:return None
    r,g,b=real.astype('i2').transpose(2,0,1)
    if kind=='lava':valid=(r>140)&(r>g+15)&(g>b+15)
    elif kind=='pumpkin':valid=(r>75)&(r>g+22)&(g>b+14)
    else:valid=(abs(r-g)<12)&(abs(g-b)<12)&(r>8)
    if valid[mask].mean()<(.32 if kind!='coal_ore' else .68):return None
    if kind=='coal_ore' and r[mask].std()<7:return None
    return mask,[a,t,u,v]


def worker(seed,smoke=False):
    assert seed in SEEDS and seed not in EVAL_SEEDS
    require_java8()
    dest=(HERE/'close_smoke' if smoke else OUT)/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    env=arena(seed,resolution=128,custom_blocks=fixture(seed),fixture_fill=True)
    tick=0
    seen=set()
    trace=(dest/'trace.jsonl').open('w',buffering=1)
    def step(cmd='',hit=False):
        nonlocal tick
        a=env.action_space.no_op()
        a['attack']=int(hit)
        if cmd:a['scene_cmd'][:len(cmd)]=np.frombuffer(cmd.encode('ascii'),np.uint8)
        ob,_,done,_=env.step(a)
        tick+=1
        if done:raise RuntimeError('episode ended')
        return ob['pov'].copy()
    def wait(n=5):
        for _ in range(n):im=step()
        return im
    def pose(x,z,yaw,pitch):
        step(f'/tp @p {x:.4f} 64 {z:.4f} {yaw:.3f} {pitch:.3f}')
        return wait()
    def add(im,kind,box,mask,red,d,seq):
        key=hashlib.sha256(im.tobytes()).hexdigest()
        if key in seen:return
        seen.add(key)
        samples.append((im,kind,box,mask,red,d,seq,tick))
    def save():
        stats=Counter(k+('_flash' if red else '') for _,k,_,_,red,*_ in samples)
        print(json.dumps(dict(tick=tick,seed=seed,split=SPLIT[seed],counts=stats)),file=trace)
        print('PROGRESS',seed,tick,stats,flush=True)
        if samples:
            np.savez_compressed(dest/'part.npz',**dict(zip(('im','kind','box','mask','red','d','seq','tick'),map(np.stack,zip(*samples)))))
            (dest/'part.npz').replace(dest/'samples.npz')
        if shutil.disk_usage('/mnt/c').free<7*2**30 or shutil.disk_usage('/mnt/d').free<9*2**30:
            raise RuntimeError('disk reserve')
        return stats
    samples=[]
    try:
        env.reset()
        for setting in ['doMobSpawning false','randomTickSpeed 0','doFireTick false','sendCommandFeedback false']:
            step('/gamerule '+setting)
        wait(30)
        for batch in range(1 if smoke else 12):
            for kind in BLOCKS:
                if kind=='lava':
                    half=batch%3
                    # Alternate a single source, narrow pools and wider pools.
                    x,z,y=-24,0,63
                    end=half if batch%2 else 0
                    bounds=f'{x-half} 63 {-end} {x+half} 63 {end}'
                elif kind=='pumpkin':
                    x,z,y=24,0,64
                    bounds='24 64 0 24 64 0'
                else:
                    x,z,y=0,25,64+(batch+seed)%3
                    bounds=f'0 {y} 25 0 {y} 25'
                views=[]
                for j in range(10):
                    angle=rng.uniform(-.93,.93) if kind=='coal_ore' else rng.uniform(-math.pi,math.pi)
                    d=rng.uniform(1.22,2.2) if j<5 else rng.uniform(2.2,4.7)
                    if kind=='lava':
                        d=half+rng.uniform(1.05,1.95 if j<7 else 3.85)
                    px,pz=x+.5-d*math.sin(angle),z+.5-d*math.cos(angle)
                    yaw,pitch=pose_for(px,pz,x+.5,z+.5,y,1.)
                    views.append((px,pz,yaw+rng.uniform(-24,24),pitch+rng.uniform(-14,14),d))
                step('/fill '+bounds+' minecraft:wool 2')
                wait(5)
                refs=[pose(*p[:4]) for p in views]
                step('/fill '+bounds+' minecraft:'+kind)
                wait(6)
                for j,(ref,p) in enumerate(zip(refs,views)):
                    im=pose(*p[:4])
                    obs=locate(ref,im,kind)
                    if obs:add(im,kind,obs[1],obs[0],False,p[-1],batch*100+10*BLOCKS.index(kind)+j)
                    if not batch and j in (0,5):
                        np.savez_compressed(dest/f'check_{kind}_{j}.npz',ref=ref,im=im)
                step('/fill '+bounds+(' minecraft:air' if kind=='pumpkin' else ' minecraft:stone'))
                wait(3)
            for j,kind in enumerate(ANIMALS*2):
                x,z=.5,(3.38 if j>=4 else .5)
                angle=rng.uniform(-.63,.63) if j>=4 else rng.uniform(-math.pi,math.pi)
                d=rng.uniform(.88,1.95)
                px,pz=x-d*math.sin(angle),z-d*math.cos(angle)
                yaw,pitch=pose_for(px,pz,x,z,64,HEIGHT[kind])
                bg=pose(px,pz,yaw+rng.uniform(-6,6),pitch+rng.uniform(-3,3))
                tag='{NoAI:1b,NoGravity:1b,Silent:1b,Tags:["near"],Rotation:[%.2ff,0f]}'%rng.uniform(-180,180)
                step(f'/summon minecraft:{kind} {x} 64 {z} '+tag)
                im=wait()
                step(hit=True)
                post=wait(4)
                step('/tp @e[tag=near] 0 -100 0')
                after=wait()
                for f,red in [(im,False),(post,True)]:
                    mask,info=difference_mask(bg,f,after,14000,128)
                    if mask is None or mask.sum()<50:continue
                    a,b,c,e=info['box']
                    if mask.sum()<.18*(c-a)*(e-b):continue
                    if red:
                        r,g,bl=f.astype('i2').transpose(2,0,1)
                        if ((r>g+55)&(r>bl+55)&(r>95)&mask).sum()<25:continue
                    add(f,kind,info['box'],mask,red,d,batch*100+50+j)
            counts=save()
            if batch==1 and any(counts[k]==0 for k in BLOCKS):
                raise RuntimeError('Missing class, inspect paired check frames')
        (dest/'done.json').write_text(json.dumps(dict(seed=seed,split=SPLIT[seed],counts=counts,ticks=tick)))
    finally:
        trace.close()
        env.close()


def main():
    smoke='--smoke' in sys.argv
    if '--worker' in sys.argv:
        worker(int(sys.argv[-1]),smoke)
        return
    if not smoke:
        for p in sorted((HERE/'close_smoke').glob('*/check_*.npz')):
            kind=p.name.split('_')[1]
            with np.load(p) as pair:
                result=locate(pair['ref'],pair['im'],kind)
            print('CHECK',p.name,result[1] if result else 'rejected',flush=True)
            if kind=='lava' and not result:
                raise RuntimeError('lava reference check failed')
    for seed in (SEEDS[:1] if smoke else SEEDS):
        if not smoke and (OUT/str(seed)/'done.json').exists():continue
        guard()
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker']+
                       (['--smoke'] if smoke else [])+[str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':main()
