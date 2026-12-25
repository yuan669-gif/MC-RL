import argparse,json
from pathlib import Path
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.macros import MACRO_INDEX
from mc_rl.render import save_replay
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 expert=Expert(seed=71)
 env=TaskEnv(make_base_factory('minerl',privileged=True,action_repeat=8),expert=expert,record=True,record_every=1)
 try:
  for seed in range(1200,1212):
   obs=env.reset('hunt',seed);data={k:[] for k in ('vec','pov','mask','labels')};info={}
   for decision in range(1000):
    # Dedicated hunter: skip wood preparation, so labels teach animal tracking.
    expert.mem=env.mem
    if env.state['air']<290:name=expert.go_home(env.state,env.mem)
    else:name=expert.hunt(env.state,env.priv)
    label=MACRO_INDEX[name]
    for k in ('vec','pov','mask'):data[k].append(obs[k].copy())
    data['labels'].append(label)
    obs,_,done,info=env.step(label)
    if decision%100==0:print('FOOD_COLLECT',seed,decision,'meat',env.state['meat'],flush=True)
    if done:break
   np.savez_compressed(out/('hunt_%s.npz'%seed),**{k:np.stack(v) for k,v in data.items()})
   row={'seed':seed,'decisions':len(data['labels']),'meat':env.state['meat'],'ticks':env.mem.ticks,'complete_episode':bool(done)}
   rows.append(row);(out/'episodes.json').write_text(json.dumps(rows,indent=2))
   print('FOOD_DEMO',row,flush=True)
 finally:env.close()
if __name__=='__main__':main()
