import argparse,json,copy
from pathlib import Path
import numpy as np,torch
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.tasks import get_task
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_chain import load_skill_agent
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--checkpoint',required=True);a=p.parse_args()
torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(409)
teacher=Expert(seed=409);student=load_skill_agent(a.checkpoint);env=TaskEnv(make_base_factory('minerl',privileged=True,action_repeat=8),expert=teacher)
allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','chop','attack'}
rows=[]
try:
 for seed in range(2000,2012):
  task=copy.deepcopy(get_task('wood'));task.horizon=6000;task.stop_on_success=False
  obs=env.reset(task,seed);student.reset();student.mem=env.mem;data={k:[] for k in ('vec','pov','mask','labels')};interventions=0
  for step in range(900):
   label=env.expert_action()
   for k in ('vec','pov','mask'):data[k].append(obs[k].copy())
   data['labels'].append(label)
   action=label
   if rng.random()<.7:
    student._observe_safety(env.state)
    proposed=student._policy(student.wood_model,{'pov':obs['pov']},env.state,'wood',allowed)
    chosen=student._recover_water(env.state) if env.state['air']<290 else student._movement_safety(proposed,{'pov':obs['pov']},env.state)
    interventions+=int(chosen!=proposed)
    # TaskEnv's indexed action set has no lateral swim primitive.
    chosen=chosen if chosen in MACRO_INDEX else 'forward_jump'
    action=MACRO_INDEX[chosen];student.pending=chosen
   else:student.pending=None
   obs,_,done,info=env.step(action)
   if step%100==0:print('SAFETY_DEMO_PROGRESS',seed,step,env.state['log'],flush=True)
   if done or env.state['log']>=3:break
  np.savez_compressed(out/('wood_%s.npz'%seed),**{k:np.stack(v) for k,v in data.items()})
  row={'seed':seed,'logs':env.state['log'],'samples':len(data['labels']),'ticks':env.mem.ticks,'safety_interventions':interventions}
  rows.append(row);(out/'episodes.json').write_text(json.dumps(rows,indent=2));print('SAFETY_DEMO_DONE',row,flush=True)
finally:env.close()
