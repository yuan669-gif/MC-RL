import argparse,json
from pathlib import Path
from collections import Counter
from food_training_env import make_training_env
from mc_rl.skill_chain import load_skill_agent
from mc_rl.features import snapshot
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
for seed in (1400,1401,1402):
 env=make_training_env(seed,inventory=[{'type':'log','quantity':3}]);agent=load_skill_agent(a.checkpoint);agent.food_model=None
 try:
  obs=env.reset();trace=[]
  for step in range(1600):
   obs,_,done,info=env.step(agent(obs,env));s=snapshot(obs)
   if step%8==0:trace.append({k:s[k] for k in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','x','y','z')})
   if s['wooden_sword']>=1 and s['wooden_pickaxe']>=1:break
   if done or agent.phase=='survival':break
  row={'seed':seed,'diagnostic_only':True,'initial_logs_supplied':3,'success':s['wooden_sword']>=1 and s['wooden_pickaxe']>=1,'ticks':info['survival_steps'],'inventory':{k:s[k] for k in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe')},'macros':dict(Counter(agent.macros)),'phase_history':agent.phase_history}
  rows.append(row);(out/'report.json').write_text(json.dumps(rows,indent=2));(out/('trace_%s.json'%seed)).write_text(json.dumps(trace));print('TOOL_DIAGNOSTIC',row,flush=True)
 finally:env.close()
