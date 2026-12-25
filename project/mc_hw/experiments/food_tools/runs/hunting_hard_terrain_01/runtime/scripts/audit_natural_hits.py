"""Diagnostic-only observers. Policy receives original standard observations only."""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from mc_rl.features import snapshot,pov_array
from mc_rl.hunt_detection import load_detection_agent
from mc_rl.privileged import _build_handlers,extract

def identity_handler():
 from minerl.herobraine.hero import spaces
 from minerl.herobraine.hero.handlers.translation import TranslationHandler
 class Identity(TranslationHandler):
  def __init__(self):super().__init__(spaces.Box(low=-100000,high=100000,shape=(24,8),dtype=np.float32));self.tokens={}
  def to_string(self):return 'priv_audit_entities'
  def xml_template(self):return ''
  def from_universal(self,x):return self.space.no_op()
  def from_hero(self,info):
   result=np.zeros((24,8),np.float32);px=info.get('xpos',info.get('XPos'));py=info.get('ypos',info.get('YPos'));pz=info.get('zpos',info.get('ZPos'));ray=info.get('LineOfSight') or {};n=0
   if px is None:return result
   for e in info.get('priv_entities') or []:
    if e.get('name') not in ('Cow','Pig') or not e.get('id') or 'life' not in e:continue
    token=self.tokens.setdefault(e['id'],len(self.tokens)+1);hit=ray.get('hitType')=='entity' and sum((float(ray.get(k,1e6))-float(e[k]))**2 for k in ('x','y','z'))<.01
    result[n]=(token,1 if e['name']=='Cow' else 2,e['x']-px,e['y']-py,e['z']-pz,float(e['life']),float(hit),1.);n+=1
    if n==24:break
   return result
 return Identity

def make_audit_env(seed):
 from survive_day.survive_specs import SurviveDayEnvSpec
 from survive_day.wrappers import SurviveDayWrapper
 grid,entities,ray=_build_handlers();identity=identity_handler()
 class Audit(SurviveDayEnvSpec):
  def create_observables(self):return super().create_observables()+[grid(),entities(),ray(),identity()]
 return SurviveDayWrapper(Audit(seed).make(),action_repeat=1,strip_reward=True,max_episode_steps=24000)

def animals(obs):
 return {int(r[0]):dict(token=int(r[0]),kind='Cow' if r[1]==1 else 'Pig',dx=float(r[2]),dy=float(r[3]),dz=float(r[4]),health=float(r[5]),ray=bool(r[6])) for r in np.asarray(obs.get('priv_audit_entities',np.zeros((0,8)))).reshape(-1,8) if r[7]>.5}

def associate_drop(events,before,after,tick):
 matched=[]
 for token,old in before.items():
  if token not in after or after[token]['health']>=old['health']:continue
  candidates=[e for e in events if 0<=tick-e['tick']<=10 and e['ray_target_token']==token]
  if candidates:
   event=candidates[-1];event['associated_health_loss']+=old['health']-after[token]['health'];matched.append(dict(tick=tick,token=token,before=old['health'],after=after[token]['health'],attack_tick=event['tick']))
 return matched

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seeds',default='3900,4001,4101');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);summaries=[]
 for seed in map(int,a.seeds.split(',')):
  file=out/f'episode_{seed}.json'
  if file.exists():summaries.append(json.loads(file.read_text()));continue
  env=make_audit_env(seed);agent=load_detection_agent(a.checkpoint,a.base);events=[];drops=[];previous_attack=False;key_ticks=0;food_entered=False;frames=[];frame_trace=[];start=time.time()
  try:
   obs=env.reset();tick=0;done=False
   with (out/f'actions_{seed}.jsonl').open('w') as log:
    while not done and tick<10064:
     before=animals(obs);standard={k:v for k,v in obs.items() if not k.startswith('priv_') and k!='privileged'};action=agent(standard,env);attack=bool(action.get('attack',0));state=snapshot(obs);priv=extract(obs) or {};ray=priv.get('ray');food=agent.phase=='food';food_entered|=food
     if food and attack:key_ticks+=1
     if food and attack and not previous_attack:
      target=next((e for e in before.values() if e['ray']),None);event=dict(tick=tick,attack_key=1,ray=ray,ray_target_token=target['token'] if target else None,ray_target_health=target['health'] if target else None,associated_health_loss=0.,macro=agent.pending);events.append(event);print('ACTUAL_ATTACK_PRESS',seed,event,flush=True)
     if food or (events and tick-events[-1]['tick']<16):log.write(json.dumps(dict(tick=tick,attack=int(attack),macro=agent.pending,phase=agent.phase,ray=ray,animals=list(before.values()),pitch=state['pitch'],yaw=state['yaw']))+'\n')
     obs,_,done,info=env.step(action);tick=int(info.get('survival_steps',tick+1));after=animals(obs);drops.extend(associate_drop(events,before,after,tick));previous_attack=attack
     if food and (attack or (events and tick-events[-1]['tick']<16)):frames.append(pov_array(obs));frame_trace.append(dict(ticks=tick,macro=agent.pending,phase=agent.phase,life=state['life'],food=state['food'],score=0,reward=0,newly=[]))
     if tick%500==0:
      row=dict(seed=seed,tick=tick,phase=agent.phase,actual_attack_presses=len(events),associated_animal_health_drop_attacks=sum(e['associated_health_loss']>0 for e in events));(out/'current.json').write_text(json.dumps(row,indent=2));log.flush();print('HIT_AUDIT_PROGRESS',row,flush=True)
   row=dict(seed=seed,diagnostic_only=True,privileged_observer_not_policy_input=True,food_entered=bool(food_entered),ticks=tick,actual_attack_key_ticks=key_ticks,actual_attack_presses=len(events),ray_aimed_at_animal=sum(e['ray_target_token'] is not None for e in events),ray_animal_within3=sum(e['ray_target_token'] is not None and e['ray'] is not None and e['ray']['distance']<=3 for e in events),associated_health_drop_attacks=sum(e['associated_health_loss']>0 for e in events),total_associated_health_loss=sum(e['associated_health_loss'] for e in events),meat=snapshot(obs)['meat'],events=events,health_drops=drops,wall_seconds=time.time()-start)
   file.write_text(json.dumps(row,indent=2));summaries.append(row);(out/'report.json').write_text(json.dumps(dict(episodes=summaries,association_rule='same UUID ray target before attack, health drop within 10 ticks; missing entity is not counted as death'),indent=2));print('HIT_AUDIT_DONE',row,flush=True)
   if frames:
    from mc_rl.render import save_replay
    save_replay(str(out),f'hit_audit_{seed}',dict(frames=np.stack(frames),trace=frame_trace,episode=dict(survival_steps=tick,died=snapshot(obs)['alive']<.5),seed=seed))
  finally:env.close()
if __name__=='__main__':main()
