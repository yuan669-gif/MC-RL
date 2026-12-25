import json
from pathlib import Path
from food_training_env import make_training_env
from mc_rl.skill_chain import load_skill_agent
from mc_rl.features import snapshot
import argparse
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args()
env=make_training_env(1399,meal=True);agent=load_skill_agent(a.checkpoint)
try:
 obs=env.reset();before=snapshot(obs);history=[]
 for step in range(80):
  obs,_,done,info=env.step(agent(obs,env))
  s=snapshot(obs);history.append({'food':s['food'],'beef':s['beef'],'hand':s['hand'],'macro':agent.pending})
  if s['food']>before['food'] and s['beef']<before['beef']:break
  if done:break
 passed=s['food']>before['food'] and s['beef']<before['beef']
 Path(a.out).write_text(json.dumps({'diagnostic_only':True,'initial_inventory_supplied':True,'initial_food':before['food'],'initial_beef':before['beef'],'passed':passed,'history':history},indent=2))
 print('MEAL_DIAGNOSTIC',passed,flush=True)
 if not passed:raise RuntimeError('real meal diagnostic failed')
finally:env.close()
