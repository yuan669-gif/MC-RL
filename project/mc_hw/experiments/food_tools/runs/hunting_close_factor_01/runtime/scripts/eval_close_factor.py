"""Frozen visual model + existing navigation controller, AI-enabled animals. No training."""
import argparse,json,math,time
from pathlib import Path
import numpy as np,torch
from mc_rl.features import snapshot,pov_array
from mc_rl.privileged import _build_handlers,extract,BLOCK_CODES
from mc_rl.hunt_detection import load_detection_agent
from mc_rl.hunt_local_species import load_species
from mc_rl.hunt_close_factor import FactorNet
from mc_rl.hunt_factor_control import FactorControlAgent
from audit_natural_hits import identity_handler,animals,associate_drop
from collect_hard_terrain import choose_ground

class GroundingAdapter:
    def __init__(self,scorer,threshold,old):self.scorer=scorer;self.threshold=threshold;self.old=old
    def locate(self,image,threshold,device='cpu'):
        with torch.no_grad():heat=self.scorer.scores(torch.as_tensor(image[None]))[0].numpy()
        y,x=np.unravel_index(heat.argmax(),heat.shape);score=float(heat[y,x]);result=[]
        if score>=self.threshold:result.append(dict(kind='animal',center=((x+.5)/heat.shape[1],(y+.5)/heat.shape[0]),confidence=score,verifier_probability=1.))
        result.extend(d for d in self.old.locate(image,[2.,.85],device) if d['kind']=='item');return result

def make_scene(seed,mode,cfg):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers
    BLOCK_CODES.update(snow=10,snow_layer=11);grid,entity,ray=_build_handlers();identity=identity_handler()
    class Scene(SurviveDayEnvSpec):
        def create_observables(self):return super().create_observables()+[grid(),entity(),ray(),identity()]
        def create_agent_start(self):
            out=[handlers.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
            placement=cfg.get('placement') or (dict(x=.5,y=64,z=.5,yaw=0.,pitch=10.) if mode=='flat' else None)
            if placement:out.append(handlers.AgentStartPlacement(**placement))
            return out
        def create_server_world_generators(self):return [handlers.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')] if mode=='flat' else super().create_server_world_generators()
        def create_server_initial_conditions(self):return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            t=cfg.get('target');return [handlers.DrawingDecorator('<DrawEntity x="{x}" y="{y}" z="{z}" type="{species}"/>'.format(**t))] if t else []
    return SurviveDayWrapper(Scene(seed).make(),action_repeat=1,strip_reward=True,max_episode_steps=24000)

def evaluate(run,seed,mode,baseline):
    manifest=json.loads((run/'experiment.json').read_text());cfg={};env=make_scene(seed,mode,cfg);agent=load_detection_agent(manifest['navigation_checkpoint'],manifest['wood_checkpoint']);scorer,checkpoint=load_species(manifest['visual_checkpoint'])
    agent.detector=GroundingAdapter(scorer,checkpoint['threshold'],agent.detector);agent.detector_threshold=[checkpoint['threshold'],.85]
    if not baseline:
        close=torch.load(run/'training/candidate.pt',map_location='cpu');agent.__class__=FactorControlAgent;agent.reset();agent.close_net=FactorNet().eval();agent.close_net.load_state_dict(close['state_dict']);agent.close_threshold=close['validation']['attack_threshold'];agent.alignment_threshold=close['validation']['alignment_threshold']
    events=[];drops=[];previous_attack=False;key_ticks=0;distances=[];frames=[];trace=[];target_token=None;target_origin=None;motion=0.;pre_attack_motion=0.;last_animal=None;initial_health=None;last_health=None;ray_ticks=0;initial_player=None;max_player_move=0.;start=time.time();seen=tracked=0
    try:
        obs=env.reset();state=snapshot(obs)
        if mode=='flat':target=dict(x=.5+(-1 if seed%2 else 1)*1.5,y=64.,z=5.)
        else:target=choose_ground(state,extract(obs),3.,6.5)
        if target is None:return dict(seed=seed,mode=mode,baseline=baseline,skipped='no_safe_ground')
        yaw=math.degrees(math.atan2(-(target['x']-state['x']),target['z']-state['z']));cfg['placement']=dict(x=state['x'],y=state['y'],z=state['z'],yaw=yaw+(-15 if seed%2 else 15),pitch=10.);cfg['target']=dict(target,species='Cow' if seed%2==0 else 'Pig');obs=env.reset()
        for _ in range(12):obs,_,done,_=env.step(env.action_space.no_op())
        state=snapshot(obs);initial_player=(state['x'],state['z']);agent._env=env;agent.phase='food';agent.food_start=0;agent.food_resume='survival'
        available=animals(obs)
        if available:
            target_token=min(available,key=lambda k:(available[k]['dx']+state['x']-target['x'])**2+(available[k]['dz']+state['z']-target['z'])**2);initial_health=available[target_token]['health']
        else:return dict(seed=seed,mode=mode,baseline=baseline,skipped='no_observed_animal_after_settle')
        for tick in range(2400):
            before=animals(obs);state=snapshot(obs);max_player_move=max(max_player_move,math.hypot(state['x']-initial_player[0],state['z']-initial_player[1]))
            if target_token in before:
                animal=before[target_token];distance=math.hypot(animal['dx'],animal['dz']);distances.append(distance);last_health=animal['health'];world=(animal['dx']+state['x'],animal['dz']+state['z'])
                if target_origin is None:target_origin=world
                motion=max(motion,math.hypot(world[0]-target_origin[0],world[1]-target_origin[1]));last_animal=world
                if not events:pre_attack_motion=max(pre_attack_motion,math.hypot(world[0]-target_origin[0],world[1]-target_origin[1]))
            standard={k:v for k,v in obs.items() if not k.startswith('priv_') and k!='privileged'};action=agent(standard,env);attack=bool(action.get('attack',0));key_ticks+=int(attack);ray=extract(obs).get('ray') or {};ray_token=next((k for k,e in before.items() if e['ray']),None);ray_ticks+=int(ray_token==target_token and ray_token is not None)
            if attack and not previous_attack:events.append(dict(tick=tick,ray_target_token=ray_token if ray.get('distance',100)<=3 else None,raw_ray_target_token=ray_token,associated_health_loss=0.,ray=ray))
            detected=getattr(agent,'detected',None);seen+=int(detected is not None);tracked+=int(detected is not None and ray_token==target_token and ray_token is not None)
            if tick%8==0:
                frames.append(pov_array(obs));trace.append(dict(tick=tick,position=[state['x'],state['y'],state['z']],target_distance=distances[-1] if target_token in before and distances else None,attack=attack,ray_target=ray_token==target_token and ray_token is not None,macro=agent.pending,diagnostic=getattr(agent,'mask_diagnostic',{})))
            obs,_,done,_=env.step(action);drops.extend(associate_drop(events,before,animals(obs),tick+1));previous_attack=attack
            if tick%300==0:print('DYNAMIC_PROGRESS',mode,seed,'baseline',baseline,'tick',tick,'attacks',len(events),'damaging',sum(e['associated_health_loss']>0 for e in events),'meat',snapshot(obs)['meat'],flush=True)
            if done or snapshot(obs)['meat']>0:break
        target_damage=sum(e['associated_health_loss'] for e in events if e['ray_target_token']==target_token);initial_distance=distances[0] if distances else None;minimum=min(distances) if distances else None
        return dict(seed=seed,mode=mode,baseline=baseline,ticks=tick+1,animal_AI_enabled=True,animal_max_displacement=motion,pre_attack_animal_displacement=pre_attack_motion,observed_pre_attack_motion=pre_attack_motion>=.5,observed_animal_movement=motion>=.5,target_token=target_token,initial_distance=initial_distance,minimum_distance=minimum,player_displacement=max_player_move,approach_distance_reduced=bool(initial_distance is not None and minimum<=initial_distance-1 and max_player_move>=.5),reached_within3=bool(minimum is not None and minimum<=3 and max_player_move>=.5),visual_target_ticks=seen,visual_and_ray_target_ticks=tracked,ray_target_ticks=ray_ticks,actual_attack_presses=len(events),attack_key_ticks=key_ticks,damaging_attacks=sum(e['associated_health_loss']>0 for e in events),target_associated_health_loss=target_damage,kill_confirmed=bool(initial_health is not None and (target_damage>=initial_health or (last_health is not None and last_health<=0))),meat_gain=snapshot(obs)['meat'],events=events,health_drops=drops,wall_seconds=time.time()-start,sword_supplied=True,animal_supplied=True,normal_spawn_score=False,privileged_observers_for_diagnostics_only=True,controller_unchanged=baseline)
    finally:
        out=run/('baseline' if baseline else 'candidate');out.mkdir(exist_ok=True)
        if frames:np.savez_compressed(out/f'replay_{mode}_{seed}.npz',frames=np.stack(frames));(out/f'trace_{mode}_{seed}.json').write_text(json.dumps(trace,indent=2))
        env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();run=Path(a.run);torch.set_num_threads(1);summary={}
    for baseline in [False,True]:
        name='baseline' if baseline else 'candidate';(run/'status.txt').write_text('EVALUATING_DYNAMIC_'+name.upper());out=run/name;out.mkdir(exist_ok=True);rows=[]
        for mode,seeds in [('flat',[7800,7801]),('natural',[7810,7811,7812,7813])]:
            for seed in seeds:
                f=out/f'episode_{mode}_{seed}.json';row=json.loads(f.read_text()) if f.exists() else evaluate(run,seed,mode,baseline);f.write_text(json.dumps(row,indent=2));rows.append(row);(out/'report.json').write_text(json.dumps(rows,indent=2));print('DYNAMIC_DONE',row,flush=True)
        summary[name]={mode:dict(episodes=sum(r['mode']==mode and 'skipped' not in r for r in rows),observed_moving=sum(r['mode']==mode and r.get('observed_animal_movement',False) for r in rows),approached=sum(r['mode']==mode and r.get('approach_distance_reduced',False) for r in rows),real_damage=sum(r['mode']==mode and r.get('damaging_attacks',0)>0 for r in rows),kill_confirmed=sum(r['mode']==mode and r.get('kill_confirmed',False) for r in rows),meat_success=sum(r['mode']==mode and r.get('meat_gain',0)>0 for r in rows)) for mode in ['flat','natural']}
    summary['limitations']=['Supplied animal and wooden sword; not full natural survival','Same layout/seed, animal AI trajectories are not identical between models','Frozen visual and original search; candidate changes only close-range factor control'];(run/'summary.json').write_text(json.dumps(summary,indent=2));(run/'status.txt').write_text('COMPLETE_CLOSE_FACTOR_PILOT')
if __name__=='__main__':main()
