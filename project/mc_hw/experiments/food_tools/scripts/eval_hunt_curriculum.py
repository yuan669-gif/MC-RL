"""Independent close-hunting evaluation; supplied sword/animal, natural terrain."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from mc_rl.features import snapshot,pov_array
from mc_rl.privileged import extract
from mc_rl.hunt_curriculum import CurriculumNet,scalar_state,low_action
from mc_rl.hunt_navigation import relocation_safe
from collect_natural_hunt_labels import choose_ground
from collect_hunt_curriculum import make_scene
from audit_natural_hits import animals
from mc_rl.hunt_detection import load_detection_agent,HuntDetector

def evaluate(seed,checkpoint,out,baseline=False):
    cfg={};env=make_scene(seed,cfg);data=torch.load(checkpoint,map_location='cpu');net=CurriculumNet();net.load_state_dict(data['state_dict']);net.eval();hidden=None;previous=0;last_attack=-100;events=[];lastpos=None;stuck=0;frames=[];rayticks=0;previous_attack=False;key_ticks=0;held_index=0
    agent=None;item_detector=None
    if not baseline:
        root=Path(__file__).resolve().parents[1];old=torch.load(root/'runs/hunting_navigation_02/weights/navigation.pt',map_location='cpu');item_detector=HuntDetector().eval();item_detector.load_state_dict(old['state_dict'])
    if baseline:
        root=Path(__file__).resolve().parents[1];agent=load_detection_agent(str(root/'runs/hunting_navigation_02/weights/navigation.pt'),str(root/'frozen/bc_wood_safety/skills.pt'))
    try:
        obs=env.reset();state=snapshot(obs);ground=choose_ground(state,extract(obs),2.5,6.5)
        if ground is None:return dict(seed=seed,skipped='no_safe_spawn_ground')
        cfg['placement']=dict(x=state['x'],y=state['y'],z=state['z'],yaw=float((seed%8)*45),pitch=10.);cfg['target']=dict(ground,species='Cow' if seed%2==0 else 'Pig');obs=env.reset()
        if agent:agent._env=env;agent.phase='food';agent.food_start=0;agent.food_resume='survival'
        for tick in range(1800):
            state=snapshot(obs);before=animals(obs);raytarget=next((k for k,e in before.items() if e['ray']),None);rayticks+=int(raytarget is not None)
            standard={k:v for k,v in obs.items() if not k.startswith('priv_') and k!='privileged'}
            if agent:action=agent(standard,env)
            else:
                with torch.no_grad():heat,logits,newhidden=net(torch.as_tensor(pov_array(standard)[None,None]),torch.as_tensor(scalar_state(state,previous)[None,None]),hidden)
                if tick%4==0:hidden=newhidden
                heat=heat.sigmoid()[0,0].numpy();score=float(heat.max());y,x=np.unravel_index(heat.argmax(),heat.shape);x=(x+.5)/16;y=(y+.5)/16
                if score<data['threshold']:index=3 if state['pitch']>3 else 2
                elif x<.43:index=1
                elif x>.57:index=2
                elif y<.43:index=3
                elif y>.57:index=4
                else:index=int(logits[0,0].argmax())
                # Pickup remains a separate frozen RGB skill, not blind forward movement after target loss.
                items=[]
                if tick-last_attack<160:
                    items=[d for d in item_detector.locate(pov_array(standard),[2.,.85]) if d['kind']=='item']
                    if items:
                        ix,iy=items[0]['center'];index=1 if ix<.43 else 2 if ix>.57 else 3 if iy<.43 else 4 if iy>.57 else 5
                if index in (5,6) and (not relocation_safe(pov_array(standard),state) or stuck>24):index=2
                if tick%4==0:held_index=index
                emitted=held_index if tick%4==0 or held_index in (5,6) else 0
                if emitted in (5,6) and score<data['threshold'] and not items:emitted=0
                action=low_action(env,emitted,state,tick,last_attack);previous=held_index
            attack=bool(action.get('attack',0));key_ticks+=int(attack)
            if attack and not previous_attack:last_attack=tick;events.append(dict(tick=tick,token=raytarget,damage=0.))
            previous_attack=attack
            obs,_,done,_=env.step(action);after=animals(obs)
            for token,e in before.items():
                if token in after and after[token]['health']<e['health']:
                    candidates=[v for v in events if v['token']==token and 0<=tick-v['tick']<=10]
                    if candidates:candidates[-1]['damage']+=e['health']-after[token]['health']
            if lastpos is not None:stuck=stuck+1 if math.hypot(state['x']-lastpos[0],state['z']-lastpos[1])<.02 else 0
            lastpos=(state['x'],state['z'])
            if tick%8==0:frames.append(pov_array(obs))
            if tick%300==0:print('CLOSE_EVAL',seed,tick,'baseline',baseline,'attacks',len(events),'hits',sum(e['damage']>0 for e in events),flush=True)
            if done or snapshot(obs)['meat']>0:break
        row=dict(seed=seed,baseline=baseline,natural_terrain=True,supplied_animal=True,sword_supplied=True,normal_spawn_evaluation=False,ticks=tick+1,attack_key_ticks=key_ticks,attack_presses=len(events),ray_animal_ticks=rayticks,damaging_attacks=sum(e['damage']>0 for e in events),associated_health_loss=sum(e['damage'] for e in events),meat=snapshot(obs)['meat'],events=events)
        np.savez_compressed(out/f'replay_{seed}.npz',frames=np.stack(frames));return row
    finally:env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();run=Path(a.run);torch.set_num_threads(1)
    if not json.loads((run/'training/result.json').read_text())['passed']:
        (run/'status.txt').write_text('COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');return
    summary={}
    for baseline in (False,True):
        name='baseline_close' if baseline else 'candidate_close';out=run/name;out.mkdir(exist_ok=True);rows=[];(run/'status.txt').write_text('EVALUATING_'+name.upper())
        for seed in (5400,5401,5402,5403,5404,5405):
            file=out/f'episode_{seed}.json';row=json.loads(file.read_text()) if file.exists() else evaluate(seed,run/'training/candidate.pt',out,baseline);file.write_text(json.dumps(row,indent=2));rows.append(row);(out/'report.json').write_text(json.dumps(rows,indent=2))
        summary[name]=dict(episodes=sum('skipped' not in r for r in rows),meat_success=sum(r.get('meat',0)>0 for r in rows),episodes_with_damage=sum(r.get('damaging_attacks',0)>0 for r in rows))
    summary['next_stage']='Normal-spawn integration requires review of independent close-hunting results; no automatic promotion';(run/'summary.json').write_text(json.dumps(summary,indent=2));(run/'status.txt').write_text('COMPLETE_CURRICULUM_PILOT')
if __name__=='__main__':main()
