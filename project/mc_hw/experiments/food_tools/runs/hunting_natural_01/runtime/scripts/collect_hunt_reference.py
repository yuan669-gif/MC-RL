import argparse,json,math
from pathlib import Path
import numpy as np
from reference_arena import make_reference_arena,identity_rows
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.hunt_spatial import projection
from mc_rl.hunt_reference import GOAL_ACTIONS,center_mask,roi_mask
from mc_rl.expert import Expert,target_angles

def entity(row):return dict(name='Cow' if row[1]==1 else 'Pig',dx=float(row[2]),dy=float(row[3]),dz=float(row[4]))
def target_label(rows,token,state):
 target=next((r for r in rows if int(r[0])==token and r[5]>0),None)
 if target is None:return 0.,[.5,.5]
 point=projection(entity(target),state)
 if point is None:return 0.,[.5,.5]
 x,y,d=point
 if .05<x<.95 and .05<y<.95:
  for other in rows:
   if int(other[0])==token:continue
   q=projection(entity(other),state)
   if q is not None and q[2]<d and abs(q[0]-x)<.08 and abs(q[1]-y)<.12:return -1.,[x,y]
  return 1.,[x,y]
 return (0. if x<-.15 or x>1.15 or y<-.15 or y>1.15 else -1.),[x,y]

class Capture:
 def __init__(self,env,cache):self.env=env;self.cache=cache
 def __getattr__(self,key):return getattr(self.env,key)
 def reset(self):self.cache['raw']=self.env.reset();return self.cache['raw']
 def step(self,action):
  raw,reward,done,info=self.env.step(action);self.cache['raw']=raw;return raw,reward,done,info
 def close(self):return self.env.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--start',type=int,required=True);ap.add_argument('--count',type=int,required=True);a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);cache={};teacher=Expert(seed=209);report=json.loads((out/'diagnostics.json').read_text()) if (out/'diagnostics.json').exists() else []
 env=TaskEnv(lambda seed:Capture(make_reference_arena(seed),cache),expert=teacher)
 try:
  for seed in range(a.start,a.start+a.count):
   if (out/f'reference_{seed}.npz').exists():continue
   obs=reset_with_retry(env,'hunt',seed);rows=identity_rows(cache['raw']);target=min(rows,key=lambda r:math.hypot(r[2],r[4]),default=None)
   if target is None:raise RuntimeError('Identity labels missing at reset')
   token=int(target[0]);other_token=next((int(r[0]) for r in rows if int(r[0])!=token),-1);goal=goal_mask=goal_pose=alt_goal=alt_mask=alt_pose=None;goal_tick=alt_tick=0;previous=len(GOAL_ACTIONS);perturb=[];attacks=0;invisible=0
   data={k:[] for k in ('pov','vec','pose','ticks','previous','labels','visible','center','alt_visible','alt_center')};trace=[]
   for step in range(300):
    rows=identity_rows(cache['raw']);target=next((r for r in rows if int(r[0])==token and r[5]>0),None);st=env.state
    drops=[e for e in (env.priv or {}).get('entities',[]) if e['name'] in ('beef','porkchop','item')]
    if st['wooden_sword']>0 and st['hand']!='wooden_sword':name='equip_sword'
    elif target is not None:
     yaw,pitch,d=target_angles(float(target[2]),float(target[3])+(.65 if target[1]==1 else .4),float(target[4]));dyaw=(yaw-st['yaw']+180)%360-180;dpitch=pitch-st['pitch']
     if target[6]>.5:name='attack'
     elif abs(dyaw)>8:name='aim_right' if dyaw>0 else 'aim_left'
     elif abs(dpitch)>8:name='aim_down' if dpitch>0 else 'aim_up'
     else:name='forward_jump' if st['stuck']>=3 else 'forward'
    elif drops:
     drop=min(drops,key=lambda e:math.hypot(e['dx'],e['dz']));yaw,_,_=target_angles(drop['dx'],drop['dy'],drop['dz']);name=teacher._turn_towards(st,yaw) or 'forward'
    else:name='turn_right'
    if goal is None and name=='attack':goal=obs['pov'].copy();goal_mask=center_mask();goal_pose=np.array([st['yaw'],st['pitch']],np.float32);goal_tick=env.mem.ticks
    visible,center=target_label(rows,token,st);av,ac=target_label(rows,other_token,st)
    if goal is not None and alt_goal is None and av==1 and np.linalg.norm(np.array(ac)-np.array(center))>.16:
     alt_goal=obs['pov'].copy();alt_mask=roi_mask(ac);alt_pose=np.array([st['yaw'],st['pitch']],np.float32);alt_tick=env.mem.ticks
    if goal is not None and name in GOAL_ACTIONS:
     values=dict(pov=obs['pov'].copy(),vec=obs['vec'].copy(),pose=[st['yaw'],st['pitch']],ticks=env.mem.ticks,previous=previous,labels=GOAL_ACTIONS.index(name),visible=visible,center=center,alt_visible=av,alt_center=ac)
     for key,value in values.items():data[key].append(value)
     invisible+=int(visible==0)
    executed=perturb.pop(0) if perturb else name
    trace.append(dict(step=step,target_token=token,target_alive=target is not None,visible=visible,teacher=name,executed=executed,ticks=env.mem.ticks))
    obs,_,done,info=env.step_macro(executed);previous=GOAL_ACTIONS.index(executed) if executed in GOAL_ACTIONS else len(GOAL_ACTIONS)
    if executed=='attack':
     attacks+=1
     if attacks==1 or attacks==3:perturb=['turn_right_big' if seed%2 else 'turn_left_big']
    if done or env.state['meat']>0:break
   if goal is not None and data['labels']:
    extra=dict(goal=goal,goal_mask=goal_mask,goal_pose=goal_pose,goal_tick=goal_tick,target_token=token,alt_goal=alt_goal if alt_goal is not None else goal,alt_mask=alt_mask if alt_mask is not None else goal_mask,alt_pose=alt_pose if alt_pose is not None else goal_pose,alt_tick=alt_tick,has_alt=int(alt_goal is not None))
    np.savez_compressed(out/f'reference_{seed}.npz',**{k:np.stack(v) for k,v in data.items()},**extra)
   row=dict(seed=seed,samples=len(data['labels']),invisible_samples=invisible,reference_acquired=goal is not None,alternative_reference=alt_goal is not None,attacks=attacks,meat=env.state['meat']);report.append(row);(out/'diagnostics.json').write_text(json.dumps(report,indent=2));(out/f'trace_{seed}.json').write_text(json.dumps(trace,indent=2));print('REFERENCE_COLLECT',row,flush=True)
 finally:env.close()
if __name__=='__main__':main()
