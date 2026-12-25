import argparse,json,math
from pathlib import Path
import numpy as np
from hunting_arena import make_arena,scene
from mc_rl.task_env import TaskEnv
from mc_rl.training_runtime import reset_with_retry
from mc_rl.hunt_spatial import projection
from mc_rl.expert import Expert,target_angles

def spatial_label(state,priv):
 entries=[e for e in priv.get('entities',[]) if e['name'] in ('Cow','Pig','beef','porkchop','item')];visible=[];ambiguous=False
 for entity in entries:
  point=projection(entity,state)
  if point is None:continue
  x,y,d=point
  if .06<x<.94 and .06<y<.94 and d<=12:visible.append(((x-.5)**2+(y-.5)**2+.001*d,entity,x,y,d))
  elif -.2<x<1.2 and -.2<y<1.2:ambiguous=True
 if visible:
  _,e,x,y,d=min(visible,key=lambda q:q[0]);return 1.,[x,y],d,0 if e['name'] in ('Cow','Pig') else 1
 return (-1. if ambiguous else 0.),[.5,.5],1.,0

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--start',type=int,required=True);ap.add_argument('--count',type=int,required=True);a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);teacher=Expert(seed=107);rows=[]
 env=TaskEnv(lambda seed:make_arena(seed,action_repeat=2),action_repeat=2,expert=teacher)
 try:
  for seed in range(a.start,a.start+a.count):
   if (out/f'spatial_{seed}.npz').exists():continue
   obs=reset_with_retry(env,'hunt',seed);data={k:[] for k in ('pov','present','center','distance','kind')};preview=False
   for step in range(160):
    present,center,distance,kind=spatial_label(env.state,env.priv or {})
    data['pov'].append(obs['pov'].copy());data['present'].append(present);data['center'].append(center);data['distance'].append(distance);data['kind'].append(kind)
    if present==1 and not preview:
     from PIL import Image,ImageDraw
     image=Image.fromarray(obs['pov']).resize((256,256));draw=ImageDraw.Draw(image);x,y=[c*256 for c in center];draw.ellipse((x-5,y-5,x+5,y+5),outline='red',width=2);image.save(out/f'label_preview_{seed}.png');(out/f'label_preview_{seed}.json').write_text(json.dumps(dict(step=step,state={k:env.state[k] for k in ('x','y','z','yaw','pitch')},entities=(env.priv or {}).get('entities'),label=dict(center=center,distance=distance)),indent=2));preview=True
    targets=[e for e in (env.priv or {}).get('entities',[]) if e['name'] in ('Cow','Pig','beef','porkchop','item')]
    if step%32<24 and targets:
     e=min(targets,key=lambda e:math.hypot(e['dx'],e['dz']));height=.65 if e['name']=='Cow' else .4 if e['name']=='Pig' else .1;yaw,pitch,d=target_angles(e['dx'],e['dy']+height,e['dz']);dyaw=(yaw-env.state['yaw']+180)%360-180;dpitch=pitch-env.state['pitch']
     if abs(dyaw)>5:name='aim_right' if dyaw>0 else 'aim_left'
     elif abs(dpitch)>5:name='aim_down' if dpitch>0 else 'aim_up'
     elif d>2.3:name='tree_step'
     else:name='turn_left' if step%2 else 'turn_right'
    else:name=('turn_right_big','look_up','look_up','turn_left_big','look_down','look_down','turn_left','turn_right')[step%8]
    obs,_,done,_=env.step_macro(name)
    if done:break
   np.savez_compressed(out/f'spatial_{seed}.npz',**{k:np.stack(v) for k,v in data.items()})
   row=dict(seed=seed,kind=scene(seed)['kind'],samples=len(data['present']),positive=sum(v==1 for v in data['present']),negative=sum(v==0 for v in data['present']),ambiguous=sum(v<0 for v in data['present']));rows.append(row);(out/'diagnostics.json').write_text(json.dumps(rows,indent=2));print('SPATIAL_COLLECT',row,flush=True)
 finally:env.close()
if __name__=='__main__':main()
