import argparse,json,sys,hashlib,multiprocessing as mp,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def episode(args):
 checkpoint,seed,kind,horizon,record,out,ablate,repeat=args
 from mc_rl.hunt_spatial import load_spatial_agent as load_hunting_agent
 def load_skill_agent(checkpoint,disable_wood_learning=False):
  return load_hunting_agent(checkpoint,str(ROOT/'frozen/bc_wood_safety/skills.pt'))
 from mc_rl.features import snapshot,EpisodeMemory,pov_array
 from mc_rl.tasks import TASKS,TaskTracker,classify_death
 if kind=='mock':
  from mc_rl.mock_env import MockSurviveEnv
  env=MockSurviveEnv(seed=seed,action_repeat=repeat,privileged=False)
 else:
  from survive_day import make_env
  env=make_env(seed,action_repeat=repeat,strip_reward=True)
 agent=load_skill_agent(checkpoint,disable_wood_learning=ablate);mem=EpisodeMemory();history=[];frames=[];trace=[]
 start=time.time()
 try:
  obs=env.reset();mem.observe(snapshot(obs));trackers={t.name:TaskTracker(t)for t in TASKS}
  for t in trackers.values():t.start(snapshot(obs,mem),mem)
  done=False;step=0;info={}
  while not done and mem.ticks<horizon:
   action=agent(obs,env);obs,_,done,info=env.step(action);step+=1
   mem.ticks=int(info['survival_steps'])
   for k in ['table_pos','furnace_pos','sealed']:setattr(mem,k,getattr(agent.mem,k))
   s=snapshot(obs,mem);mem.observe(s)
   new=[]
   for name,t in trackers.items():
    _,events=t.update(s,agent.pending,repeat,final=done)
    if name=='survive_day':new=events
   history.append(s);history=history[-8:]
   if record and step%8==0:
    frames.append(pov_array(obs).copy());trace.append({**{k:s.get(k)for k in ['ticks','life','food','sun','pitch','log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','dirt']},'macro':agent.pending,'phase':agent.phase,'reward':0,'newly':new,'score':trackers['survive_day'].score})
   if step%200==0:
    from PIL import Image
    Image.fromarray(pov_array(obs)).save(Path(out)/f'live_seed{seed}.png')
    (Path(out)/f'live_seed{seed}.json').write_text(json.dumps({**s,'macro':agent.pending,'phase':agent.phase},default=float))
    print(f'progress seed={seed} ticks={mem.ticks} phase={agent.phase} logs={agent.collected_logs} sword={s["wooden_sword"]} pickaxe={s["wooden_pickaxe"]}',flush=True)
  r={'seed':seed,'environment':kind,'survival_steps':mem.ticks,'survived_day':bool(info.get('survived_day',False)),'passed_day_threshold':mem.ticks>=23800,'life':s['life'],'food':s['food'],'ended':done,'diagnostic_horizon':horizon,'phase':agent.phase,'phase_history':agent.phase_history,'skill_diagnostics':{n:t.summary()for n,t in trackers.items()},'decisions':agent.mem.decisions,'wall_seconds':time.time()-start,'ablation_untrained_wood_and_detector':ablate,'action_repeat':repeat}
  if record and frames:
   from mc_rl.render import save_replay,render_all_replays
   save_replay(out,f'skills_seed{seed}',{'frames':np.stack(frames),'trace':trace,'episode':{**trackers['survive_day'].summary(),'survival_steps':mem.ticks,'died':s['alive']<.5,'death_cause':classify_death(history)},'seed':seed});render_all_replays(out)
  return r
 finally:env.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--seeds',default='1006,1007,1008');p.add_argument('--env',default='minerl');p.add_argument('--horizon',type=int,default=6000);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',required=True);p.add_argument('--record',action='store_true');p.add_argument('--ablate',action='store_true');p.add_argument('--action-repeat',type=int,default=8);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 jobs=[(a.checkpoint,int(s),a.env,a.horizon,a.record,str(out),a.ablate,a.action_repeat)for s in a.seeds.split(',')];rows=[]
 with (out/'episodes.jsonl').open('w') as handle:
  with mp.get_context('spawn').Pool(a.workers)as pool:
   for r in pool.imap_unordered(episode,jobs):
    rows.append(r);handle.write(json.dumps(r,ensure_ascii=False)+'\n');handle.flush();print('EPISODE_DONE',r['seed'],r['survival_steps'],{n:t['milestones']for n,t in r['skill_diagnostics'].items()if n in ['wood','craft','tools']},flush=True)
 (out/'report.json').write_text(json.dumps({'episodes':rows,'environment':a.env,'horizon':a.horizon,'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
if __name__=='__main__':main()
