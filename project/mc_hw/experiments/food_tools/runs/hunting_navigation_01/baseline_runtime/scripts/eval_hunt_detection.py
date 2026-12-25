"""Equal tick-budget comparison through the actual bottom-action agent interface."""
import argparse,json,math,zipfile
from pathlib import Path
import numpy as np,torch
from hunting_arena import make_arena
from mc_rl.hunt_detection import load_detection_agent
from mc_rl.hunting import load_hunting_agent
from mc_rl.privileged import extract
from mc_rl.features import pov_array,snapshot

def replay_summary(row,state):
 # Full MineRL info contains observations/ndarrays; replay metadata uses only explicit scalars.
 return dict(row,survival_steps=int(row['ticks']),life=float(state['life']),food=float(state['food']),died=bool(state['alive']<.5))

def replay_complete(out,seed):
 path=Path(out)/'replays'/f'spatial_{seed}.npz'
 if not path.exists() or not zipfile.is_zipfile(path):return False
 try:
  with np.load(path) as replay:json.loads(str(replay['meta']));return 'frames' in replay
 except (OSError,ValueError,KeyError,zipfile.BadZipFile):return False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seeds',default='2280,2281,2282,2283');ap.add_argument('--distractors',action='store_true');ap.add_argument('--baseline',action='store_true');a=ap.parse_args();torch.set_num_threads(1)
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else []
 for seed in map(int,a.seeds.split(',')):
  if any(row['seed']==seed for row in rows) and replay_complete(out,seed):
   print('EVAL_RESUME_SKIP',seed,flush=True);continue
  if a.distractors:
   from reference_arena import make_reference_arena
   env=make_reference_arena(seed,repeat=1)
  else:env=make_arena(seed,'animal',action_repeat=1)
  agent=load_hunting_agent(a.checkpoint,a.base) if a.baseline else load_detection_agent(a.checkpoint,a.base)
  attacks=bad=0;trace=[];frames=[];frame_trace=[];ticks=0;info={};previous_decisions=0
  try:
   obs=env.reset();agent._env=env;agent.phase='food';agent.food_start=0;agent.food_resume='survival'
   for step in range(2400):
    priv=extract(obs) or {};ray=priv.get('ray') or {};ready=ray.get('hit')=='entity' and ray.get('type') in ('Cow','Pig') and ray.get('distance',100)<=3.
    # Diagnostic labels never reach the policy.
    standard={k:v for k,v in obs.items() if not k.startswith('priv_') and k!='privileged'}
    action=agent(standard,env)
    if agent.mem.decisions!=previous_decisions:
     previous_decisions=agent.mem.decisions;name=agent.pending;attacks+=int(name=='attack');bad+=int(name=='attack' and not ready)
     animals=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig')];distance=min((math.hypot(e['dx'],e['dz']) for e in animals),default=None)
     trace.append(dict(step=step,tick=ticks,action=name,ready=bool(ready),actual_distance=distance,mask=getattr(agent,'mask_diagnostic',{})))
    obs,_,done,info=env.step(action);ticks=int(info.get('survival_steps',step+1));state=snapshot(obs)
    if step%8==0:frames.append(pov_array(obs));frame_trace.append(dict(ticks=ticks,macro=agent.pending,meat=state['meat'],life=state['life'],food=state['food'],score=0,reward=0,newly=[]))
    if step%400==0:print('SPATIAL_EVAL',seed,step,'baseline',a.baseline,'meat',state['meat'],flush=True)
    if done or state['meat']>0 or ticks>=2400:break
   row=dict(verifier_stats=dict(getattr(agent.detector,'stats',{})),vision_updates=getattr(agent,'frame_updates',0),detection_updates=getattr(agent,'detection_updates',0),movement_interruptions=getattr(agent,'interruptions',0),seed=seed,baseline=a.baseline,distractors=a.distractors,first_attack_ready=next((r['ready'] for r in trace if r['action']=='attack'),None),controlled_scene=True,sword_supplied=True,action_repeat=1,tick_budget=2400,meat_gain=state['meat'],attacks=attacks,out_of_reach_attacks=bad,ticks=ticks)
   (out/f'trace_{seed}.json').write_text(json.dumps(trace,indent=2))
   from mc_rl.render import save_replay
   if frames:save_replay(str(out),f'spatial_{seed}',dict(frames=np.stack(frames),trace=frame_trace,episode=replay_summary(row,state),seed=seed))
   rows=[item for item in rows if item['seed']!=seed]+[row];(out/'results.json').write_text(json.dumps(rows,indent=2))
   print('SPATIAL_EVAL_DONE',row,flush=True)
  finally:env.close()
if __name__=='__main__':main()
