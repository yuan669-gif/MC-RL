"""Natural-spawn isolated hunt. Test active probing with one supplied sword."""
import sys,json,subprocess,shutil
from collections import Counter
import numpy as np
from active_hunt import ActiveHunter,BASE,CROP,WEIGHT,digest,HERE,guard,snapshot
from pursuit import MEAT_ITEMS
from survive_day.constants import EVAL_SEEDS
OUT=BASE/'course_hunt_06'
LIMIT=1200

def run(seed):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    require_java8()
    from minerl.herobraine.hero import handlers as h
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)])]
    agent = ActiveHunter()
    path = OUT/str(seed)
    path.mkdir()
    frames,rows = [],[]
    env = SurviveDayWrapper(Field(seed,resolution=(128,128)).make(),action_repeat=1,strip_reward=True)
    try:
        obs = env.reset()
        assert snapshot(obs)['meat']==0
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for tick in range(LIMIT):
                if tick%4==0:
                    row,motion = agent.choose(obs,tick)
                    row['motion'] = {k:np.asarray(v).tolist() for k,v in motion.items()}
                    frames.append(obs['pov'].copy())
                    rows.append(row)
                    f.write(json.dumps(row)+'\n')
                action = env.action_space.no_op()
                action.update(motion)
                if tick%4>=row.get('walk_ticks',4):
                    action['forward']=0
                if tick%4:
                    action['attack']=0
                    action['equip']='none'
                obs,_,done,_ = env.step(action)
                state = snapshot(obs)
                if done or state['meat'] or row['action']=='stop':
                    break
        np.savez_compressed(path/'frames.npz',frames=np.stack(frames),ticks=np.arange(len(rows))*4)
        end = 'meat' if state['meat'] else 'done' if done else 'stop' if row['action']=='stop' else 'budget'
        result = dict(seed=seed,ticks=tick+1,end=end,life=state['life'],air=state['air'],
                      actions=dict(Counter(r['action'] for r in rows)),resolution=128,
                      feedback=dict(Counter(r['feedback'] for r in rows if 'feedback' in r)),standard_only=True,
                      supplied_animal=False,supplied_sword=True,flat=False,
                      meat={k:state[k] for k in MEAT_ITEMS if state[k]},
                      seen=sum(r['seen'] for r in rows),confirmed=sum(r['confirmed'] for r in rows),
                      attempts=[r['tick'] for r in rows if r['action']=='attempt'])
        (path/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',seed,end,tick+1,result['meat'],result['attempts'],flush=True)
    finally:
        env.close()



def config():
    files=[HERE/x for x in ('active_hunt.py','course_active.py','hunt_search.py','follow_target.py',
                             'vegetation.py','native_128/hunt_crop_01/train.py','native_128/yolo_02_prep/yolo02_model.py')]
    return dict(budget=LIMIT,seeds=list(EVAL_SEEDS),standard_only=True,sword=True,training=False,
                hashes={str(x.relative_to(HERE)):digest(x) for x in files+[CROP,WEIGHT]})

if __name__=='__main__':
    cfg=config()
    path=OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(path.read_text())==cfg
        run(int(sys.argv[-1]))
    else:
        guard()
        OUT.mkdir(exist_ok=True)
        if path.exists():assert json.loads(path.read_text())==cfg
        else:path.write_text(json.dumps(cfg,indent=2))
        for seed in EVAL_SEEDS:
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            assert config()==cfg
            print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
