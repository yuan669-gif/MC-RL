"""Teacher diagnostics are labels only; student inputs RGB and visual candidate scalars."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from eval_dynamic_grounding import make_scene
from audit_natural_hits import animals,associate_drop
from collect_hard_terrain import choose_ground
from mc_rl.privileged import extract
from mc_rl.features import snapshot,pov_array
from mc_rl.expert import target_angles
from mc_rl.hunt_curriculum import low_action
from mc_rl.hunt_local_species import load_species
from mc_rl.hunt_close_net import action_label
from mc_rl.hunt_close_factor import supervision
from mc_rl.hunt_hard_sampling import curriculum

def collect(seed,run,out):
 m=json.loads((run/'experiment.json').read_text());net,c=load_species(m['visual_checkpoint']);cfg={};env=make_scene(seed,'natural',cfg);rows=[];factor_labels=[];sampling=[];diagnostics=[];last_attack=-100;events=[];target_token=None
 try:
  obs=env.reset();s=snapshot(obs);ground=choose_ground(s,extract(obs),2.,6.)
  if ground is None:return dict(seed=seed,skipped='no_ground')
  yaw=math.degrees(math.atan2(-(ground['x']-s['x']),ground['z']-s['z']));cfg.update(placement=dict(x=s['x'],y=s['y'],z=s['z'],yaw=yaw+20,pitch=10.),target=dict(ground,species='Cow' if seed%2==0 else 'Pig'));obs=env.reset()
  for tick in range(1840):
   s=snapshot(obs);before=animals(obs);entries=list(before.values())
   if not entries:break
   if target_token is None:target_token=min(before,key=lambda k:(before[k]['dx']+s['x']-ground['x'])**2+(before[k]['dz']+s['z']-ground['z'])**2)
   if target_token not in before:break
   e=before[target_token];distance=math.hypot(e['dx'],e['dz']);ray=extract(obs).get('ray') or {};reachable=bool(e['ray'] and ray.get('distance',100)<=2.8)
   desired,offset,attack_phase=curriculum(tick)
   target_yaw,target_pitch,_=target_angles(e['dx'],e['dy']+(.65 if e['kind']=='Cow' else .4),e['dz'])
   image=pov_array(obs)
   if tick%4==0:
    with torch.no_grad():q=net.scores(torch.as_tensor(image[None]))[0].numpy()
    y,x=np.unravel_index(q.argmax(),q.shape);scalars=np.array([s['pitch']/90,(x+.5)/32,(y+.5)/32,float(q[y,x])],np.float32);factor_labels.append(supervision(distance,e['ray'],reachable,bool(q[y,x]>=c['threshold'] and abs((x+.5)/32-.5)<=.12 and abs((y+.5)/32-.5)<=.15)));rows.append((image,scalars,action_label(distance,reachable,e['ray']),distance));sampling.append((desired,offset,tick));diagnostics.append((float(ray.get('distance',100)),(target_yaw-s['yaw']+180)%360-180,target_pitch-s['pitch'],float(e['dy']),int(e['ray'])))
   yaw,pitch,_=target_angles(e['dx'],e['dy']+(.65 if e['kind']=='Cow' else .4),e['dz']);dy=(yaw+offset-s['yaw']+180)%360-180;move_yaw=(yaw-s['yaw']+180)%360-180;dp=float(np.clip(pitch,0,55))-s['pitch'];action=env.action_space.no_op()
   if s['hand']!='wooden_sword':action['equip']='wooden_sword'
   elif attack_phase and reachable and tick-last_attack>=16:action['attack']=1;last_attack=tick;events.append(dict(tick=tick,ray_target_token=target_token,associated_health_loss=0.))
   else:
    action['camera']=np.array([np.clip(dp,-3,3),np.clip(dy,-5,5)],np.float32)
    if abs(move_yaw)<28 and abs(dp)<15:
     if distance>desired+.12:action['forward']=1;action['jump']=int(tick%20<2)
     elif not attack_phase and distance<desired-.12:action['back']=1
   obs,_,done,_=env.step(action);associate_drop(events,before,animals(obs),tick+1)
   if tick%200==0:print('CLOSE_COLLECT',seed,tick,'labels',len(rows),'hits',sum(v['associated_health_loss']>0 for v in events),flush=True)
   if done:break
  if len(rows)<8:return dict(seed=seed,skipped='too_few_samples')
  pov,scalar,label,distance=map(np.stack,zip(*rows));factors=np.array(factor_labels);np.savez_compressed(out/f'world_{seed}.npz',pov=pov,scalars=scalar,range_label=factors[:,0].astype(np.int64),range_known=factors[:,1].astype(bool),alignment=factors[:,2].astype(np.int64),attackable=factors[:,3].astype(np.int64),distance=distance,sampling=np.array(sampling),diagnostics=np.array(diagnostics))
  return dict(seed=seed,frames=len(rows),range_known=int(factors[:,1].sum()),range_counts=np.bincount(factors[factors[:,1]>0,0].astype(int),minlength=3).tolist(),alignment_positive=int(factors[:,2].sum()),attack_positive=int(factors[:,3].sum()),teacher_damaging_attacks=sum(v['associated_health_loss']>0 for v in events),AI_enabled=True,privileged_labels_only=True,range_curriculum_ticks=1440,requested_range_counts={str(d):sum(v[0]==d for v in sampling) for d in [1.05,2.2,3.,3.5]},offset_samples=sum(v[1]!=0 for v in sampling))
 finally:env.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seeds',required=True);a=ap.parse_args();run=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);rows=[]
 for seed in map(int,a.seeds.split(',')):
  f=out/f'episode_{seed}.json';r=json.loads(f.read_text()) if f.exists() else collect(seed,run,out);f.write_text(json.dumps(r,indent=2));rows.append(r);(out/'report.json').write_text(json.dumps(rows,indent=2));print('CLOSE_COLLECT_DONE',r,flush=True)
if __name__=='__main__':main()
