"""Training-only privileged teacher. Natural animals; sword supplied for diagnostics."""
import argparse,json,math
from pathlib import Path
import numpy as np
from food_training_env import make_training_env
from hunting_arena import make_arena,scene
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.expert import Expert,target_angles
from mc_rl.macros import MACRO_INDEX
from mc_rl.hunting import ACTIONS,load_hunting_agent

def targets(state,priv):
    animals=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig')]
    drops=[e for e in priv.get('entities',[]) if e['name'] in ('beef','porkchop')]
    ray=priv.get('ray') or {}
    ready=ray.get('hit')=='entity' and ray.get('type') in ('Cow','Pig') and ray.get('distance',100)<=3.0
    target=min(drops or animals,key=lambda e:math.hypot(e['dx'],e['dz']),default=None)
    # Stage is a privileged task label, NOT a claim of RGB visibility.
    phase=3 if drops else (2 if ready else 1 if animals else 0)
    return target,phase,ready

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--start',type=int,default=1700);p.add_argument('--count',type=int,default=12);p.add_argument('--arena',action='store_true');p.add_argument('--student');p.add_argument('--base');p.add_argument('--beta',type=float,default=.7);a=p.parse_args()
    rng=np.random.default_rng(92)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=json.loads((out/'diagnostics.json').read_text()) if (out/'diagnostics.json').exists() else [];teacher=Expert(seed=91)
    env=TaskEnv(lambda seed:make_arena(seed) if a.arena else make_training_env(seed),expert=teacher,record=False)
    try:
        for n,seed in enumerate(range(a.start,a.start+a.count)):
            previous=next((row for row in rows if row['seed']==seed),None)
            if previous is not None and (previous['samples']==0 or (out/f'hunt_{seed}.npz').exists()):
                print('COLLECT_RESUME_SKIP',seed,flush=True);continue
            obs=reset_with_retry(env,'hunt',seed);student=load_hunting_agent(a.student,a.base) if a.student else None
            if student is not None:student.mem=env.mem
            data={k:[] for k in ('pov','vec','labels','phase','ready')}
            radius=(3.5,8.,32.)[min(2,n//max(1,a.count//3))];recording=a.arena;initial=0 if a.arena else None
            for step in range(750):
                st=env.state;priv=env.priv or {};teacher.mem=env.mem
                target,phase,ready=targets(st,priv)
                if target and math.hypot(target['dx'],target['dz'])<=radius:
                    recording=True
                    if initial is None:initial=step
                name=teacher.hunt(st,priv)
                if a.arena and scene(seed)['kind']=='pickup':
                    sc=scene(seed);dx=sc['x']+.5-st['x'];dz=sc['z']+.5-st['z'];yaw,pitch,_=target_angles(dx,0.,dz)
                    phase=3;ready=False
                    name=teacher._turn_towards(st,yaw) or ('look_level' if abs(st['pitch'])>30 else 'forward')
                elif a.arena and scene(seed)['kind']=='search':
                    phase=0;ready=False;name='turn_right' if step%6<4 else 'forward'
                # Reject old teacher's unconfirmed close-range swing; improve aim instead.
                if name=='attack' and not ready:
                    if target:
                        yaw,pitch,_=target_angles(target['dx'],target['dy']+.6,target['dz'])
                        name=teacher._turn_towards(st,yaw) or teacher._pitch_towards(st,pitch,tolerance=5) or 'forward'
                    else:name='turn_right'
                if st['air']<290:name=teacher.go_home(st,env.mem)
                if recording and name in ACTIONS:
                    data['pov'].append(obs['pov'].copy());data['vec'].append(obs['vec'].copy())
                    data['labels'].append(ACTIONS.index(name));data['phase'].append(phase);data['ready'].append(float(ready))
                executed=name
                if recording and student is not None and name in ACTIONS:
                    proposal=student._food_action(obs,st,set(ACTIONS))
                    if rng.random()>a.beta:executed=proposal
                obs,_,done,info=env.step(MACRO_INDEX[executed])
                if step%100==0:print('COLLECT',seed,step,'samples',len(data['labels']),'meat',env.state['meat'],flush=True)
                if done or env.state['meat']>0 or (recording and step-initial>=(39 if a.arena and scene(seed)['kind']=='search' else 180 if a.arena else 250)):break
            if data['labels']:np.savez_compressed(out/f'hunt_{seed}.npz',**{k:np.stack(v) for k,v in data.items()})
            rows.append(dict(seed=seed,radius=radius,warmup_decisions=initial,samples=len(data['labels']),meat=env.state['meat'],ticks=env.mem.ticks))
            (out/'diagnostics.json').write_text(json.dumps(rows,indent=2));print('COLLECT_DONE',rows[-1],flush=True)
    finally:env.close()
if __name__=='__main__':main()
