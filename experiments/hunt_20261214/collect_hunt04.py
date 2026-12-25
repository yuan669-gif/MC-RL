"""Paired renders for training and validation only. No policy observes scene commands."""
import sys,json,subprocess,math,shutil
from pathlib import Path
import numpy as np
from hunt_probe import HERE,guard
from survive_day.constants import EVAL_SEEDS
RUN=HERE/'native_128/yolo_03_hunt/20261218_01'
OUT=HERE/'native_128/hunt04'
sys.path.insert(0,str(RUN/'src'))
from collect_new_data import arena,require_java8,pose_for,difference_mask,HEIGHT,water_blocks
SEEDS=(9910,9911,9912,9913)
assert not set(SEEDS)&set(EVAL_SEEDS)

def worker(seed):
    require_java8()
    p=OUT/str(seed)
    p.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    env=arena(seed,extra_blocks=(water_blocks(),),resolution=128)
    def step(cmd='',hit=0):
        a=env.action_space.no_op()
        a['attack']=hit
        if cmd:a['scene_cmd'][:len(cmd)]=np.frombuffer(cmd.encode(),np.uint8)
        ob,_,done,_=env.step(a)
        if done:raise RuntimeError('scene ended')
        return ob['pov'].copy()
    def wait(n):
        for _ in range(n):im=step()
        return im
    samples=[]
    try:
        env.reset()
        step('/gamerule doMobSpawning false')
        step('/gamerule randomTickSpeed 0')
        wait(25)
        tick=0
        with (p/'trace.jsonl').open('w',buffering=1) as f:
            for group in ['shore','land']:
                for i,d in enumerate([.82,.86,.9,.95,1.,1.05,1.12,1.25,1.55,2.1]):
                    if shutil.disk_usage('/mnt/c').free<7*2**30:raise RuntimeError('space')
                    for kind in ['pig','cow','sheep','chicken','wolf','chicken']:
                        dz=rng.uniform(-.62,.62) if group=='shore' else rng.uniform(-3,3)
                        x,z=(.5,3.48) if group=='shore' else (.5,.5)
                        px,pz=x-d*math.sin(dz),z-d*math.cos(dz)
                        yaw,pitch=pose_for(px,pz,x,z,64,HEIGHT[kind])
                        yaw+=rng.uniform(-7,7)
                        step(f'/tp @p {px:.3f} 64 {pz:.3f} {yaw:.2f} {pitch:.2f}')
                        bg=wait(5)
                        tag='{NoAI:1b,NoGravity:1b,Silent:1b,Tags:["near"],Rotation:[%.2ff,0f]}'%rng.uniform(-180,180)
                        step(f'/summon minecraft:{kind} {x} 64 {z} '+tag)
                        im=wait(5)
                        step(hit=int(kind!='wolf'))
                        post=wait(4)
                        step('/tp @e[tag=near] 0 -100 0')
                        after=wait(5)
                        mask,info=difference_mask(bg,im,after,14000,128)
                        ok=False
                        if mask is not None:
                            a,b,c,e=info['box']
                            ok=mask.sum()>=50 and mask.mean()>0 and mask.sum()>.18*(c-a)*(e-b) and a<80 and b<80 and c>48 and e>48
                            if ok:samples.append((im,bg,kind,group,d,info['box'],False,tick))
                        if kind!='wolf':
                            m2,inf=difference_mask(bg,post,after,14000,128)
                            if m2 is not None:
                                a,b,c,e=inf['box']
                                r,g,bl=post.astype(np.int16).transpose(2,0,1)
                                red=(r>g+55)&(r>bl+55)&(r>95)&m2
                                if m2.sum()>=50 and m2.sum()>.18*(c-a)*(e-b) and red.sum()>=25:
                                    samples.append((post,bg,kind,group,d,inf['box'],True,tick))
                        tick+=23
                        print(json.dumps(dict(tick=tick,kind=kind,d=d,group=group,ok=bool(ok),info=info)),file=f)
        np.savez_compressed(p/'pairs.npz',**dict(zip(['im','bg','kind','group','d','box','red','seq'],map(np.stack,zip(*samples)))))
        print('SAVED',seed,len(samples),flush=True)
    finally:env.close()

if __name__=='__main__':
    if '--worker' in sys.argv:worker(int(sys.argv[-1]))
    else:
        OUT.mkdir(exist_ok=True)
        for seed in SEEDS:
            if (OUT/str(seed)/'pairs.npz').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
