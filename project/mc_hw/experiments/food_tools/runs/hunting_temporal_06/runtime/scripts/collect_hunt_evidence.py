"""Training-only close misalignment negatives plus ray-confirmed positives."""
import argparse,json,math
from pathlib import Path
import numpy as np
from hunting_arena import make_arena
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.expert import Expert,target_angles,wrap

def labels(state,priv):
 entities=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig','beef','porkchop','item')]
 ray=priv.get('ray') or {};ray_animal=ray.get('hit')=='entity' and ray.get('type') in ('Cow','Pig')
 ready=bool(ray_animal and ray.get('distance',100)<=3.)
 if not entities:return (1. if ray_animal else 0.),float(ready),'ready' if ready else 'empty'
 target=min(entities,key=lambda e:math.hypot(e['dx'],e['dz']));height=.6 if target['name'] in ('Cow','Pig') else .1
 yaw,pitch,d=target_angles(target['dx'],target['dy']+height,target['dz'])
 dyaw=abs(wrap(yaw-state['yaw']));dpitch=abs(pitch-state['pitch'])
 # Clear flat scene: center safely inside FOV => positive, outside margin => negative.
 # Edge/partial cases ignored for visibility; ray-confirmed animal overrides geometry.
 visible=1. if dyaw<=27 and dpitch<=27 else 0. if dyaw>=48 or dpitch>=48 else -1.
 if ray_animal:visible=1.
 category='ready' if ready else 'near_misaligned' if d<=4.5 else 'far'
 return visible,float(ready),category

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--start',type=int,required=True);ap.add_argument('--count',type=int,default=12);a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=json.loads((out/'diagnostics.json').read_text()) if (out/'diagnostics.json').exists() else [];teacher=Expert(seed=106)
 def mode(seed):return 'pickup' if seed%6==4 else 'search' if seed%6==5 else 'animal'
 env=TaskEnv(lambda seed:make_arena(seed,mode(seed)),expert=teacher)
 try:
  for seed in range(a.start,a.start+a.count):
   if (out/f'evidence_{seed}.npz').exists():continue
   obs=reset_with_retry(env,'hunt',seed);data={k:[] for k in ('pov','vec','visible','ready','category')};teacher.mem=env.mem;perturb=0
   for step in range(96):
    visible,ready,category=labels(env.state,env.priv or {})
    data['pov'].append(obs['pov'].copy());data['vec'].append(obs['vec'].copy());data['visible'].append(visible);data['ready'].append(ready);data['category'].append(category)
    phase=step%24
    if mode(seed)=='animal' and phase<14:
     name=teacher.hunt(env.state,env.priv or {})
     if name=='attack':
      if ready:name='noop' # Keep living target for deliberate aim perturbations.
      else:
       targets=[e for e in (env.priv or {}).get('entities',[]) if e['name'] in ('Cow','Pig')]
       if targets:
        target=min(targets,key=lambda e:math.hypot(e['dx'],e['dz']));yaw,pitch,_=target_angles(target['dx'],target['dy']+.6,target['dz'])
        name=teacher._turn_towards(env.state,yaw) or teacher._pitch_towards(env.state,pitch,tolerance=5) or 'forward'
    else:
     sequence=('turn_right_big','look_up','look_up','turn_left','look_down','turn_left_big','look_down','look_down','turn_right','look_up')
     name=sequence[perturb%len(sequence)];perturb+=1
    obs,_,done,_=env.step_macro(name)
    if done:break
   np.savez_compressed(out/f'evidence_{seed}.npz',**{k:np.stack(v) for k,v in data.items()})
   row=dict(seed=seed,mode=mode(seed),samples=len(data['ready']),ready_positives=int(sum(data['ready'])),near_misaligned_negatives=sum(c=='near_misaligned' and not r for c,r in zip(data['category'],data['ready'])),visible_positives=sum(v==1 for v in data['visible']),visible_negatives=sum(v==0 for v in data['visible']))
   rows.append(row);(out/'diagnostics.json').write_text(json.dumps(rows,indent=2));print('EVIDENCE_COLLECT',row,flush=True)
 finally:env.close()
if __name__=='__main__':main()
