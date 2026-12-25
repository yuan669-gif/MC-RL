"""Natural-spawn end-to-end diagnostics, standard observations only."""
import argparse,json,time,hashlib
from pathlib import Path
from collections import deque,Counter
import numpy as np,torch
from mc_rl.hunt_detection import load_detection_agent
from mc_rl.features import snapshot,pov_array
from mc_rl.tasks import classify_death

def classify_flow(row):
 if not row['tools_complete']:return 'tools_not_completed'
 if not row['food_stage_entered']:return 'hunting_stage_not_entered'
 if row['meat_gained']==0:return 'no_meat_after_attacks' if row['hunting_attacks'] else 'no_hunting_attack'
 if row['food_restored']>0:return 'meat_obtained_and_eaten'
 return 'meat_obtained_no_eating_opportunity' if row['eating_opportunity_ticks']==0 else 'meat_obtained_eating_not_confirmed'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seeds',default='1012,1410,3400,3401,3402,3403');ap.add_argument('--horizon',type=int,default=24000);ap.add_argument('--mock',action='store_true');a=ap.parse_args();torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);report=[]
 for seed in map(int,a.seeds.split(',')):
  result=out/f'episode_{seed}.json'
  if result.exists():report.append(json.loads(result.read_text()));continue
  if a.mock:
   from mc_rl.mock_env import MockSurviveEnv
   env=MockSurviveEnv(seed=seed,action_repeat=1,privileged=False)
  else:
   from survive_day import make_env
   env=make_env(seed,action_repeat=1,strip_reward=True)
  agent=load_detection_agent(a.checkpoint,a.base);frames=[];frame_trace=[];events=[];history=deque(maxlen=120);stages=Counter();ticks=0;decisions=0;logs=meat=restored=consumed=opportunities=attacks=0;tools=False;food_entered=False;min_food=20.;max_sword=max_pick=0.;started=time.time();last_phase=None
  try:
   obs=env.reset();previous=snapshot(obs);done=False
   # No privileged fields, supplied inventory, warm-up teacher, teleport or phase override.
   with (out/f'trace_{seed}.jsonl').open('w') as trace:
    while not done and ticks<a.horizon:
     standard={k:v for k,v in obs.items() if not k.startswith('priv_') and k!='privileged'};action=agent(standard,env)
     if agent.mem.decisions!=decisions:
      decisions=agent.mem.decisions;diag=getattr(agent,'mask_diagnostic',{});stages[diag.get('stage','none')]+=int(agent.phase=='food');attacks+=int(agent.phase=='food' and agent.pending=='attack')
      trace.write(json.dumps(dict(pitch=previous['pitch'],yaw=previous['yaw'],camera=[float(v) for v in action.get('camera',[0,0])],ticks=ticks,phase=agent.phase,macro=agent.pending,life=previous['life'],food=previous['food'],meat=previous['meat'],x=previous['x'],y=previous['y'],z=previous['z'],mask=diag))+'\n')
     opportunities+=int(previous['meat']>0 and previous['food']<=16)
     obs,_,done,info=env.step(action);ticks=int(info.get('survival_steps',ticks+1));s=snapshot(obs,agent.mem);s['ticks']=ticks;history.append(s);logs+=max(0,s['log']-previous['log']);meat+=max(0,s['meat']-previous['meat']);max_sword=max(max_sword,s['wooden_sword']);max_pick=max(max_pick,s['wooden_pickaxe']);min_food=min(min_food,s['food']);food_entered|=agent.phase=='food'
     if agent.pending=='eat' and s['meat']<previous['meat']:consumed+=previous['meat']-s['meat'];restored+=max(0,s['food']-previous['food'])
     for key,value in [('first_log',logs>=1),('three_logs',logs>=3),('sword',max_sword>=1),('pickaxe',max_pick>=1),('food_stage',food_entered),('meat',meat>0),('eating',restored>0)]:
      if value and not any(e['event']==key for e in events):events.append(dict(event=key,ticks=ticks));print('MILESTONE',seed,key,ticks,flush=True)
     tools|=s['wooden_sword']>=1 and s['wooden_pickaxe']>=1
     if ticks%16==0:
      frames.append(pov_array(obs));frame_trace.append(dict(ticks=ticks,macro=agent.pending,phase=agent.phase,life=s['life'],food=s['food'],meat=s['meat'],score=0,reward=0,newly=[]))
     if ticks%400==0:
      live=dict(pitch=s['pitch'],yaw=s['yaw'],search_relocations=getattr(getattr(agent,'search_plan',None),'relocations',0),attack_budget_resets=getattr(getattr(agent,'attack_budget',None),'resets',0),seed=seed,ticks=ticks,phase=agent.phase,macro=agent.pending,logs=logs,tools_complete=tools,meat_gained=meat,food=s['food'],life=s['life'],food_restored=restored,mask=getattr(agent,'mask_diagnostic',{}));(out/'current.json').write_text(json.dumps(live,indent=2));trace.flush();print('NATURAL_PROGRESS',live,flush=True)
     previous=s
   died=s['alive']<.5;row=dict(search_relocations=getattr(getattr(agent,'search_plan',None),'relocations',0),attack_budget_resets=getattr(getattr(agent,'attack_budget',None),'resets',0),navigation_disengagements=getattr(agent,'nav_disengagements',0),verifier_stats=dict(getattr(agent.detector,'stats',{})),motion_resets=getattr(agent,'motion_resets',0),upward_target_resets=getattr(agent,'upward_resets',0),upward_camera_blocked=getattr(agent,'upward_blocked',0),seed=seed,environment='mock' if a.mock else 'natural_minerl',controlled_scene=False,sword_supplied=False,teacher_warmup=False,action_repeat=1,survival_steps=ticks,passed_day_threshold=ticks>=23800,died=bool(died),death_cause_heuristic=classify_death(list(history)) if died else None,logs_collected=logs,tools_complete=bool(tools),food_stage_entered=bool(food_entered),hunting_attacks=attacks,meat_gained=meat,meat_consumed=consumed,food_restored=restored,eating_opportunity_ticks=opportunities,min_food=min_food,final_food=s['food'],final_life=s['life'],events=events,stages=dict(stages),wall_seconds=time.time()-started,decisions=decisions)
   row['flow_result']=classify_flow(row)
   if frames:
    from mc_rl.render import save_replay
    save_replay(str(out),f'natural_{seed}',dict(frames=np.stack(frames),trace=frame_trace,episode=dict(survival_steps=ticks,died=bool(died),death_cause=row['death_cause_heuristic']),seed=seed))
   result.write_text(json.dumps(row,indent=2));report.append(row);(out/'report.json').write_text(json.dumps(dict(episodes=report,checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),diagnostic_only=True),indent=2));print('NATURAL_DONE',row,flush=True)
  finally:env.close()
if __name__=='__main__':main()
