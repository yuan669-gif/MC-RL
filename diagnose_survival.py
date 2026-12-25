"""Read-only observer around a frozen policy; writes every completed episode."""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--ticks',type=int,default=24000);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,'/home/nxz/mc_upstream')
entry=Path('/home/nxz/mc_work/submission_frozen_20261209/submission.py')
spec=importlib.util.spec_from_file_location('submission',entry);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from survive_day import make_env
from survive_day.eval import AgentEnvView
from final_bc_wood.features import snapshot
agent=m.agent;env=make_env(a.seed,action_repeat=1,strip_reward=True);started=time.time();frames=[];frame_steps=[];last_life=20;done=False
def write(name,data):
 t=a.out/(name+'.tmp');t.write_text(json.dumps(data,indent=2));t.replace(a.out/name)
try:
 obs=env.reset();view=AgentEnvView(env)
 with (a.out/'trace.jsonl').open('w') as log:
  for tick in range(a.ticks):
   action=agent(obs,view);obs,_,done,info=env.step(action);s=snapshot(obs,agent.mem)
   damaged=s['life']<last_life
   if tick%20==0 or damaged or done:
    row=dict(tick=tick+1,phase=agent.phase,macro=agent.pending,queue=len(agent.queue),mem_ticks=agent.mem.ticks,
             state={k:float(s[k]) for k in ['life','food','air','x','y','z','yaw','pitch','dirt','log','sky','dy','damage_recent'] if k in s},
             sealed=agent.mem.sealed,water_recovery_until=agent.water_recovery_until,
             action={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in action.items()})
    log.write(json.dumps(row)+'\n');log.flush()
   if tick%100==0 or damaged or done:frames.append(obs['pov'].copy());frame_steps.append(tick+1)
   if tick%1000==0:
    write('progress.json',dict(tick=tick+1,phase=agent.phase,life=s['life'],elapsed=time.time()-started))
    np.savez_compressed(a.out/'frames_partial.npz',frames=np.stack(frames),ticks=np.array(frame_steps))
    print('DIAGNOSTIC',tick+1,agent.phase,s['life'],flush=True)
   last_life=s['life']
   if done:break
 write('result.json',dict(seed=a.seed,ticks=tick+1,done=done,life=float(s['life']),food=float(s['food']),
      official_ten_seed_score=False,diagnostic_only=True,phase_history=agent.phase_history,elapsed=time.time()-started))
 np.savez_compressed(a.out/'frames.npz',frames=np.stack(frames),ticks=np.array(frame_steps))
 if frames:Image.fromarray(frames[-1]).resize((512,512),Image.Resampling.NEAREST).save(a.out/'last_frame.png')
 print('DIAGNOSTIC_COMPLETE',flush=True)
except BaseException as exc:
 write('failure.json',dict(error=repr(exc)));raise
finally:env.close()
