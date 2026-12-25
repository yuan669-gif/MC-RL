import argparse,sys,json,multiprocessing as mp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

def worker(args):
 seeds,out=args
 from mc_rl.expert import Expert
 from mc_rl.skill_chain import load_skill_agent
 from mc_rl.macros import MACROS,MACRO_INDEX
 student=load_skill_agent('/home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01/model/skills_underside.pt')
 rng=np.random.default_rng(204)
 from mc_rl.task_env import TaskEnv,make_base_factory
 from mc_rl.render import save_replay
 env=TaskEnv(make_base_factory('minerl',privileged=True,action_repeat=8),expert=Expert(seed=32),record=True,record_every=1)
 results=[]
 try:
  for seed in seeds:
   data={k:[]for k in ['vec','pov','mask','labels']};obs=env.reset('wood',seed);done=False
   while not done:
    label=env.expert_action()
    for k in ['vec','pov','mask']:data[k].append(obs[k])
    data['labels'].append(label)
    executed=label
    if rng.random()<.3:
     allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','chop','attack'}
     action=student._policy(student.wood_model,{'pov':obs['pov']},env.state,'wood',allowed)
     executed=MACRO_INDEX[action]
    obs,_,done,info=env.step(executed)
   arrays={k:np.stack(v)for k,v in data.items()};np.savez_compressed(Path(out)/f'wood_{seed}.npz',**arrays)
   save_replay(out,f'teacher_wood_seed{seed}',{'frames':np.stack(env.frames),'trace':env.trace,'episode':info['episode'],'seed':seed})
   results.append(info['episode']);print('WOOD_DEMO',seed,'samples',len(data['labels']),'score',info['episode']['score'],'logs',info['episode']['collected'].get('log',0),flush=True)
 finally:env.close()
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();Path(a.out).mkdir(parents=True,exist_ok=True)
 seeds=list(range(1700,1712))
 with mp.get_context('spawn').Pool(1)as pool:results=pool.map(worker,[(seeds[i::3],a.out)for i in range(3)])
 (Path(a.out)/'episodes.json').write_text(json.dumps(sum(results,[]),indent=2));print('WOOD_DEMOS_COMPLETE',flush=True)
