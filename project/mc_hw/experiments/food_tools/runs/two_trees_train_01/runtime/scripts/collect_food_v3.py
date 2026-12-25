import argparse,json
from pathlib import Path
import numpy as np,torch
from food_training_env import make_training_env
from mc_rl.task_env import TaskEnv
from mc_rl.expert import Expert
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_chain import load_skill_agent
from mc_rl.render import save_replay
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--beta',type=float,default=1);p.add_argument('--start',type=int,default=1300);p.add_argument('--count',type=int,default=12);a=p.parse_args()
 torch.set_num_threads(1);rng=np.random.default_rng(83);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 student=load_skill_agent(a.checkpoint);teacher=Expert(seed=83)
 env=TaskEnv(lambda seed:make_training_env(seed),expert=teacher,record=True,record_every=1)
 allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','attack'}
 rows=[]
 try:
  for seed in range(a.start,a.start+a.count):
   obs=env.reset('hunt',seed);data={k:[] for k in ('vec','pov','mask','labels','attack_ready')}
   stats={'seed':seed,'animal_visible_steps':0,'attack_steps':0,'attack_ready_steps':0,'out_of_reach_attacks':0,'drop_visible_steps':0,'student_steps':0,'beta':a.beta}
   for decision in range(750):
    teacher.mem=env.mem;st=env.state;priv=env.priv or {}
    animals=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig')]
    drops=[e for e in priv.get('entities',[]) if e['name'] in ('beef','porkchop')]
    stats['animal_visible_steps']+=int(bool(animals));stats['drop_visible_steps']+=int(bool(drops))
    name=teacher.go_home(st,env.mem) if st['air']<290 else teacher.hunt(st,priv)
    label=MACRO_INDEX[name]
    ray=priv.get('ray') or {}
    ready=ray.get('hit')=='entity' and ray.get('type') in ('Cow','Pig') and ray.get('distance',100)<=3.2
    if name in allowed:
     for k in ('vec','pov','mask'):data[k].append(obs[k].copy())
     data['labels'].append(label)
     data['attack_ready'].append(float(ready))
    executed=label
    if name in allowed and rng.random()>a.beta:
     model=student.food_model
     action=student._food_action({'pov':obs['pov']},st,allowed)
     executed=MACRO_INDEX[action];stats['student_steps']+=1
    stats['attack_steps']+=int(executed==MACRO_INDEX['attack'])
    stats['attack_ready_steps']+=int(ready)
    stats['out_of_reach_attacks']+=int(executed==MACRO_INDEX['attack'] and not ready)
    obs,_,done,info=env.step(executed)
    if decision%100==0:print('HUNT_PROGRESS',seed,decision,'meat',env.state['meat'],flush=True)
    if done:break
   np.savez_compressed(out/('hunt_%s.npz'%seed),**{k:np.stack(v) for k,v in data.items()})
   stats.update(meat=env.state['meat'],ticks=env.mem.ticks,samples=len(data['labels']))
   rows.append(stats);(out/'diagnostics.json').write_text(json.dumps(rows,indent=2))
   save_replay(str(out),'hunt_%s'%seed,{'frames':np.stack(env.frames),'trace':env.trace,'episode':info.get('episode',{}),'seed':seed})
   print('HUNT_DONE',stats,flush=True)
 finally:env.close()
if __name__=='__main__':main()
