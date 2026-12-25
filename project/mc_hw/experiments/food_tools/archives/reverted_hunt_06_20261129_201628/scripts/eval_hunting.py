import argparse,json,math
from pathlib import Path
from food_training_env import make_training_env
from hunting_arena import make_arena
from collect_hunting import targets
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.expert import Expert
from mc_rl.hunting import load_hunting_agent,ACTIONS
from mc_rl.macros import MACRO_INDEX

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--base',required=True);p.add_argument('--out',required=True);p.add_argument('--arena',action='store_true');p.add_argument('--seeds');a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];teacher=Expert(seed=93)
 env=TaskEnv(lambda seed:make_arena(seed,mode='animal') if a.arena else make_training_env(seed),expert=teacher,record=True)
 try:
  for seed in ([int(s) for s in a.seeds.split(',')] if a.seeds else ((1900,1901,1902,1903) if a.arena else (1800,1801,1802,1803))):
   obs=reset_with_retry(env,'hunt',seed);agent=load_hunting_agent(a.checkpoint,a.base);agent.mem=env.mem;started=a.arena;start_meat=0;attacks=bad=0;stages={};trace=[]
   for step in range(750):
    target,phase,ready=targets(env.state,env.priv or {});teacher.mem=env.mem
    if not started and target and math.hypot(target['dx'],target['dz'])<=3.5:
     started=True;start_meat=env.state['meat']
    if started:
     name='equip_sword' if env.state['hand']!='wooden_sword' else agent._food_action(obs,env.state,set(ACTIONS))
     if name=='attack':attacks+=1;bad+=int(not ready)
     stages[agent.hunt_stage]=stages.get(agent.hunt_stage,0)+1
    else:name=teacher.hunt(env.state,env.priv or {})
    trace.append(dict(step=step,student=started,phase=agent.hunt_stage,action=name,meat=env.state['meat'],ready=bool(ready),proposal=getattr(agent,'hunt_proposal',None),predicted_ready=getattr(agent,'hunt_ready_probability',None),safety_override=getattr(agent,'hunt_safety_override',False),guard_reason=agent.hunt_guard.reason,visible_probability=agent.hunt_visible_probability,tracking_reason=agent.hunt_tracker.reason,tracking_confidence=agent.hunt_tracker.confidence,x=env.state['x'],z=env.state['z'],yaw=env.state['yaw'],pitch=env.state['pitch'],target_distance=math.hypot(target['dx'],target['dz']) if target else None))
    obs,_,done,info=env.step_macro(name)
    if step%100==0:print('EVAL_HUNT',seed,step,'student',started,'meat',env.state['meat'],flush=True)
    if done or (a.arena and step>=249) or (started and env.state['meat']>start_meat):break
   row=dict(seed=seed,diagnostic_only=True,sword_supplied=True,privileged_teacher_warmup=not a.arena,controlled_scene=a.arena,valid_diagnostic=started,invalid_reason=None if started else 'teacher_never_reached_animal',student_started=started,meat_gain=env.state['meat']-start_meat if started else 0,attacks=attacks,out_of_reach_attacks=bad,stages=stages)
   rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2));(out/f'trace_{seed}.json').write_text(json.dumps(trace,indent=2))
   from mc_rl.render import save_replay
   import numpy as np
   save_replay(str(out),f'hunt_{seed}',dict(frames=np.stack(env.frames),trace=env.trace,episode=info.get('episode',{}),seed=seed))
   print('EVAL_DONE',row,flush=True)
 finally:env.close()
if __name__=='__main__':main()
