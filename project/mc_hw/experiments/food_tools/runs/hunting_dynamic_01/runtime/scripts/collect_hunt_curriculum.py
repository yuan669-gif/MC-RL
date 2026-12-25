"""Natural-terrain supplied-animal curriculum, NOT normal-spawn evaluation.
Ray-confirmed positives; uncertain projected animal regions are ignored, never negative.
Privileged teacher/UUID health observers are only used here and by diagnostics.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from mc_rl.features import snapshot,pov_array
from mc_rl.privileged import extract,_build_handlers
from mc_rl.expert import target_angles
from mc_rl.hunt_spatial import projection
from mc_rl.hunt_curriculum import low_action,scalar_state
from collect_natural_hunt_labels import choose_ground,clear_line
from audit_natural_hits import identity_handler,animals

def make_scene(seed,cfg):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers
    grid,entity,ray=_build_handlers();identity=identity_handler()
    class Scene(SurviveDayEnvSpec):
        def create_observables(self):return super().create_observables()+[grid(),entity(),ray(),identity()]
        def create_agent_start(self):
            result=[handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
            if cfg.get('placement'):result.append(handlers.AgentStartPlacement(**cfg['placement']))
            return result
        def create_server_initial_conditions(self):return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=0),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=True)]
        def create_server_decorators(self):
            if not cfg.get('target'):return []
            return [handlers.DrawingDecorator('<DrawEntity x="{x}" y="{y}" z="{z}" type="{species}"/>'.format(**cfg['target']))]
    return SurviveDayWrapper(Scene(seed).make(),action_repeat=1,strip_reward=True,max_episode_steps=24000)

def ray_labels(obs):
    state=snapshot(obs);priv=extract(obs);yy,xx=np.mgrid[:16,:16];target=np.zeros((16,16),np.float32);mask=np.ones((16,16),bool)
    # Conservative boxes ignore partly visible/occluded animals; no body-center visibility test.
    for e in priv.get('entities',[]):
        if e['name'] not in ('Cow','Pig'):continue
        q=projection(e,state)
        if q is None:continue
        x,y,d=q
        if -.3<x<1.3 and -.3<y<1.3:
            radius=max(.055,.7/max(1.,d));mask[(abs((xx+.5)/16-x)<radius*1.6)&(abs((yy+.5)/16-y)<radius*2.)]=False
    ray_entities=[e for e in animals(obs).values() if e['ray']]
    confirmed=False
    for observed in ray_entities:
        e=dict(observed,name=observed['kind']);q=projection(e,state)
        # Collision-box grazing/blocked body center is uncertain, never a negative animal label.
        if q is not None and abs(q[0]-.5)<.045 and abs(q[1]-.5)<.06 and clear_line(priv,e):confirmed=True
    if confirmed:
        disk=(xx-7.5)**2+(yy-7.5)**2<=2.25
        target[disk]=1.;mask[disk]=True
    return target,mask,confirmed

def teacher(obs,tick,last_attack,lastpos):
    state=snapshot(obs);priv=extract(obs);ray=priv.get('ray') or {}
    if any(e['ray'] for e in animals(obs).values()) and ray.get('distance',100)<=3. and tick-last_attack>=14:return 7
    targets=[e for e in priv['entities'] if e['name'] in ('Cow','Pig')]
    if not targets:return 2
    e=min(targets,key=lambda e:e['dx']**2+e['dz']**2)
    yaw,pitch,d=target_angles(e['dx'],e['dy']+(.65 if e['name']=='Cow' else .4),e['dz']);dy=(yaw-state['yaw']+180)%360-180;dp=float(np.clip(pitch,0,65))-state['pitch']
    if abs(dy)>4:return 2 if dy>0 else 1
    if abs(dp)>3:return 4 if dp>0 else 3
    if d>2.1:
        stuck=lastpos is not None and math.hypot(state['x']-lastpos[0],state['z']-lastpos[1])<.03
        return 6 if stuck and tick%16<8 else 5
    return 0

def collect(seed,out,horizon):
    cfg={};env=make_scene(seed,cfg);rows=[];presses=hits=0;loss=0.;last_attack=-100;previous=0;lastpos=None;pending=[]
    try:
        obs=env.reset();state=snapshot(obs);ground=choose_ground(state,extract(obs),2.5,6.5)
        if ground is None:return dict(seed=seed,skipped='no_safe_spawn_ground')
        cfg['placement']=dict(x=state['x'],y=state['y'],z=state['z'],yaw=float((seed%8)*45),pitch=10.)
        cfg['target']=dict(ground,species='Cow' if seed%2==0 else 'Pig');obs=env.reset()
        held=0
        for tick in range(horizon):
            state=snapshot(obs);target,mask,confirmed=ray_labels(obs);before=animals(obs)
            # Start with background rotations; then demonstrate actual approach/attack.
            if tick%4==0:
                action_id=2 if tick<384 else teacher(obs,tick,last_attack,lastpos)
                if tick<384 and state['pitch']>1:action_id=3
                held=action_id
                rows.append((pov_array(obs),target,mask,scalar_state(state,previous),action_id,confirmed))
            else:action_id=held if held in (5,6) else 0
            action=low_action(env,action_id,state,tick,last_attack)
            if action.get('attack',0):
                last_attack=tick;presses+=1
                token=next((k for k,e in before.items() if e['ray']),None)
                pending.append((tick,token))
            nextobs,_,done,_=env.step(action);after=animals(nextobs)
            for token,e in before.items():
                if token in after and after[token]['health']<e['health'] and any(k==token and 0<=tick-t<=10 for t,k in pending):
                    hits+=1;loss+=e['health']-after[token]['health']
            lastpos=(state['x'],state['z']);previous=held;obs=nextobs
            if tick%100==0:print('COLLECT_PROGRESS',seed,tick,'ray_positive',sum(r[5] for r in rows),'hits',hits,flush=True)
            if done:break
        image,target,mask,scalars,action,confirmed=map(np.stack,zip(*rows))
        np.savez_compressed(out/f'world_{seed}.npz',pov=image,target=target,mask=mask,scalars=scalars,action=action,confirmed=confirmed)
        # Review artifacts are original pixels enlarged with nearest-neighbor, not extra observations.
        from PIL import Image,ImageDraw
        indices=np.unique(np.r_[np.flatnonzero(confirmed)[::max(1,int(confirmed.sum())//8)],np.arange(0,len(rows),max(1,len(rows)//8))])[:24]
        sheet=Image.new('RGB',(6*192,math.ceil(len(indices)/6)*216))
        for j,k in enumerate(indices):
            view=Image.fromarray(image[k]).resize((192,192),Image.NEAREST);sheet.paste(view,((j%6)*192,(j//6)*216));ImageDraw.Draw(sheet).text(((j%6)*192,(j//6)*216+193),f'{seed}:{k} ray={int(confirmed[k])}',fill='white')
        sheet.save(out/f'review_{seed}.png')
        return dict(seed=seed,frames=len(rows),ray_positive=int(confirmed.sum()),background_frames=int(np.sum(mask.all((1,2))&~confirmed)),actual_attack_presses=presses,associated_health_drops=hits,associated_health_loss=loss,meat=snapshot(obs)['meat'],natural_terrain=True,supplied_animal=True,sword_supplied=True)
    finally:env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--seeds',required=True);ap.add_argument('--horizon',type=int,default=1280);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    report=[]
    for seed in map(int,a.seeds.split(',')):
        file=out/f'episode_{seed}.json'
        row=json.loads(file.read_text()) if file.exists() else collect(seed,out,a.horizon)
        file.write_text(json.dumps(row,indent=2));report.append(row);(out/'report.json').write_text(json.dumps(report,indent=2));print('COLLECT_DONE',row,flush=True)
if __name__=='__main__':main()
