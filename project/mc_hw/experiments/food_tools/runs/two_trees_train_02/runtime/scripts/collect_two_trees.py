import argparse,json,sys
from pathlib import Path
from collections import Counter
from copy import deepcopy
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.tasks import get_task
from mc_rl.macros import MACRO_INDEX
from mc_rl.render import save_replay
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
expert=Expert(seed=305);env=TaskEnv(make_base_factory('minerl',privileged=True,action_repeat=8),expert=expert,record=True,record_every=1)
rows=[]
try:
 for seed in range(1900,1912):
  task=deepcopy(get_task('wood'));task.horizon=6000;task.stop_on_success=False
  obs=env.reset(task,seed);data={k:[] for k in ('vec','pov','mask','labels')};counts=Counter();last=0;last_column=None;switch=False
  for step in range(900):
   st=env.state;priv=env.priv or {};gain=max(0,int(st['log']-last));last=st['log']
   # Quota uses harvested blocks rather than delayed item pickup.
   for point in priv.get('logs') or []:
    key=expert._key(st,point)
    if counts[(key[0],key[2])]>=2:expert.blacklist.add(key)
   expert.mem=env.mem
   if switch:name='turn_right_big';switch=False
   else:name=expert.go_home(st,env.mem) if st['air']<290 else expert.chop_toward(st,priv)
   if name=='chop' and expert.target is not None:last_column=(expert.target[0],expert.target[2])
   label=MACRO_INDEX[name]
   for k in ('vec','pov','mask'):data[k].append(obs[k].copy())
   before={expert._key(st,point) for point in priv.get('logs') or []}
   data['labels'].append(label);obs,_,done,info=env.step(label)
   after={expert._key(env.state,point) for point in (env.priv or {}).get('logs') or []}
   if name=='chop' and last_column is not None:
    removed=[key for key in before-after if (key[0],key[2])==last_column
             and abs(key[0]-st['x'])<=4 and abs(key[2]-st['z'])<=4]
    counts[last_column]+=len(removed)
    if counts[last_column]>=2:switch=True
   if done or env.state['log']>=4:break
  np.savez_compressed(out/('wood_%s.npz'%seed),**{k:np.stack(v) for k,v in data.items()})
  row={'seed':seed,'logs':env.state['log'],'ticks':env.mem.ticks,'samples':len(data['labels']),'tree_column_counts':{str(k):v for k,v in counts.items() if v}}
  rows.append(row);(out/'episodes.json').write_text(json.dumps(rows,indent=2))
  save_replay(str(out),'two_trees_%s'%seed,{'frames':np.stack(env.frames),'trace':env.trace,'episode':info.get('episode',{}),'seed':seed})
  print('TWO_TREE_DEMO',row,flush=True)
finally:env.close()
