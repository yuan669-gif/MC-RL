"""Closed-loop controlled diagnostics with one free-moving prey and a pond."""
import sys,json,subprocess,shutil
from collections import Counter
import numpy as np
from active_hunt import snapshot,BASE,guard,digest,WEIGHT,CROP,HERE
from refined03 import RUN
from validate_hunt04 import NewVision,BEST
from pursuit04 import NearVision,Follow,follow_step
from close_hunt import make_close_hunter,SCALE,LIMIT,in_reach
from pursuit import MEAT_ITEMS
from survive_day.constants import EVAL_SEEDS
OUT=BASE/'hunt04/live'
CASES={9895:'Pig',9896:'Cow',9897:'Sheep',9898:'Chicken'}
assert not set(CASES)&set(EVAL_SEEDS)

def worker(seed):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    require_java8()
    class Flat(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [h.SimpleInventoryAgentStart([dict(type='wooden_sword',quantity=1)]),
                    h.AgentStartPlacement(x=.5,y=64.,z=.5,yaw=0.,pitch=12.)]
        def create_server_world_generators(self):
            return [h.FlatWorldGenerator(force_reset=True,generatorString='3;7,62*3,2;1;')]
        def create_server_initial_conditions(self):
            return [h.TimeInitialCondition(allow_passage_of_time=False,start_time=1000),
                    h.WeatherInitialCondition('clear'),h.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            blocks='<DrawCuboid x1="-7" y1="63" z1="6" x2="7" y2="63" z2="11" type="water"/>'
            return [h.DrawingDecorator(blocks+'<DrawEntity x="1" y="64" z="4" type="%s"/>'%CASES[seed])]
    path=OUT/str(seed)
    path.mkdir()
    agent=make_close_hunter(NewVision())
    agent.drop_search=Follow()
    def measure(d):
        ok=in_reach(d)
        d['box_area']=d['w']*d['h']
        d['min_area']=(SCALE[d['kind']]/LIMIT)**2*(1+((d['cx']-64)**2+(d['cy']-64)**2)/1024)**1.5
        return ok
    agent.in_reach=measure
    env=SurviveDayWrapper(Flat(seed,resolution=(128,128)).make(),action_repeat=1,strip_reward=True)
    rows,frames=[],[]
    try:
        ob=env.reset()
        assert not snapshot(ob)['meat']
        with (path/'trace.jsonl').open('w',buffering=1) as f:
            for t in range(480):
                if not t%4:
                    row,motion=follow_step(agent,ob,t)
                    if motion.get('attack'):
                        assert row['near'] and row['centered'] and not row['wolf_conflict']
                    row['motion']={k:np.asarray(v).tolist() for k,v in motion.items()}
                    frames.append(ob['pov'].copy())
                    rows.append(row)
                    print(json.dumps(row),file=f)
                action=env.action_space.no_op()
                action.update(motion)
                if t%4>=row.get('walk_ticks',4):action['forward']=0
                if t%4:action.update(attack=0,equip='none')
                ob,_,done,_=env.step(action)
                s=snapshot(ob)
                if s['meat'] or done or row['action']=='stop':break
        np.savez_compressed(path/'frames.npz',frames=frames,ticks=np.arange(len(rows))*4)
        result=dict(seed=seed,kind=CASES[seed],ticks=t+1,meat={k:s[k] for k in MEAT_ITEMS if s[k]},
                    actions=dict(Counter(r['action'] for r in rows)),feedback=dict(Counter(r['feedback'] for r in rows if 'feedback' in r)),
                    attempts=[r['tick'] for r in rows if r['action']=='attempt'])
        (path/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',result,flush=True)
    finally:env.close()

if __name__=='__main__':
    files=[HERE/n for n in ('pilot_best04.py','validate_hunt04.py','pursuit04.py','refined03.py','active_hunt.py','chase_hunt.py','feedback_hunt.py','close_hunt.py','tight_hunt.py')]
    cfg={str(p.relative_to(HERE)):digest(p) for p in files+[CROP,WEIGHT,BEST,RUN/'src/yolo03_adapter.py',RUN/'src/water_filter.py']}
    config=OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(config.read_text())==cfg
        worker(int(sys.argv[-1]))
    else:
        guard()
        OUT.mkdir(exist_ok=True)
        if config.exists():assert json.loads(config.read_text())==cfg
        else:config.write_text(json.dumps(cfg,indent=2))
        for seed in CASES:
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
