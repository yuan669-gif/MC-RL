"""Time-boxed joint diagnostic on ordinary observations. No starting items."""
import sys,json,math,shutil,subprocess
from pathlib import Path
import numpy as np, cv2
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from run_wood_navigation import WEIGHTS,guard
sys.argv.extend(['--code-dir',str(HERE/'code')])
from day_chain import (DayAgent,load_day_agent,Observer,record,write_json,make_env,
                       AgentEnvView,BatchWoodProbe,TaskTracker,get_task)
from final_bc_wood.features import MEAT_ITEMS
from course_recover05 import Hunter
from recover05 import RecoverTrack,angle,offset,wolf
from hunt_search import Relocate,FlashCheck,shore_features
from active_hunt import background
from close_hunt import in_reach
from survive_day.survive_specs import require_java8
from survive_day.constants import EVAL_SEEDS
from spare_pick import spare_recipe

LIMITS=dict(explore=1600,wood=2400,craft=3600,tools=4200,hunt=6000,eat=7200)
OUT=HERE/'native_128/joint03'

class FourLogs(DayAgent):
    pick_target=2
    def reset(self):
        super().reset()
        self.spare_attempts=0

    def choose(self,obs,s):
        if self.phase=='wood':
            b=self.batch
            if b.phase=='scan' and s['log']>=1 and s['pitch']<0:
                pos=tuple(s[k] for k in 'xyz')
                drift=math.dist(pos,b.trunk_pose)
                if .45<drift<1.55 and abs(pos[1]-b.trunk_pose[1])<.45:
                    b.trunk_pose=pos
                    b.pitches.extend([(-1,-73.),(-2,-82.),(-3,-89.)])
            return BatchWoodProbe.choose(self,obs,s)
        self.probe={}
        if s['air']<290:return self._recover_water(s)
        if s['wooden_sword'] and (s['wooden_pickaxe'] or self.sword_only):
            extra=spare_recipe(s,self.pick_target)
            if extra and getattr(self,'spare_attempts',0)<6*(self.pick_target-1):
                self.spare_attempts=getattr(self,'spare_attempts',0)+1
                return extra
            return 'equip_sword'
        # Two logs can still buy a table and sword if pickaxe is unaffordable.
        if not s['wooden_sword'] and self.sword_only:
            if s['log']:return 'craft_planks'
            if not s['stick']:return 'craft_stick'
            if self.mem.table_pos is None:
                return 'place_table' if s['crafting_table'] else 'craft_table'
            return 'craft_sword'
        return self._tool_action(s) or 'look_level'

class LocalTrack(RecoverTrack):
    # Keep only geometrically plausible proposals after a consistent sighting.
    def __call__(self,a,s,t,row,options,move):
        if (0<t-self.seen<=12 and len(self.votes)>=2 and t-a.last_attack>48
                and not self.wolves and not row.get('hurt') and a.stuck<2):
            same=[o for o in options if o[2] and abs(angle(s['yaw']+o[3]-a.lock))<22]
            if same:options[:]=same
            elif abs(angle(a.lock-s['yaw']))<36 and abs(a.elev)<30:
                water,_=shore_features(cv2.resize(self.im,(64,64),interpolation=cv2.INTER_AREA))
                if water<.2:
                    dx=angle(a.lock-s['yaw'])
                    return move('local_search',dx,.5*(a.elev-s['pitch']),2 if abs(dx)<18 else 0)
        return super().__call__(a,s,t,row,options,move)

class Joint:
    log_target=4
    limits=LIMITS
    def __init__(self):
        self.wood=load_day_agent(WEIGHTS)
        self.wood.__class__=FourLogs
        self.h=Hunter()
        self.h.agent.drop_search=self.h.check=LocalTrack()
        self.phase='explore'
        self.events=[]
        self.roam=Relocate()
        self.roam.reset()
        self.hazard=FlashCheck()
        self.sight=None
        self.motion=None
        self.last_swing=-100
        self.started=0
        self.ate=False
        self.first_use=None

    def early_exit(self,phase,t,s):
        return None

    def advance(self,t,s,placed):
        while self.phase!='end':
            p=self.phase
            ok=dict(explore=s['dist']>=32,wood=s['log']>=self.log_target,craft=placed,
                    tools=s['wooden_sword'] and s['wooden_pickaxe'] and s['hand']=='wooden_sword',
                    hunt=s['meat']>0,eat=self.ate)[p]
            why='success' if ok else 'timeout' if t>=self.limits[p] else None
            if not why:why=self.early_exit(p,t,s)
            if not why and p=='craft' and s['log']*4+s['planks']<8 and t==self.started:why='insufficient_material'
            if not why and p=='tools' and not placed:why='no_table'
            if not why and p=='tools' and self.wood.sword_only and s['hand']=='wooden_sword':why='sword_only'
            if not why and p=='eat' and not s['meat']:why='no_meat'
            if not why:break
            e=dict(phase=p,start=self.started,end=t,reason=why,logs=s['log'],meat=s['meat'],food=s['food'])
            print('STAGE',e,flush=True)
            self.events.append(e)
            self.phase=(list(self.limits)+['end'])[len(self.events)]
            self.started=t
            self.motion=None
            self.wood.queue.clear()
            if self.phase=='craft':
                self.wood.phase='craft'
                self.wood.sword_only=s['log']*4+s['planks']<11
            if self.phase=='hunt' and self.sight:
                when,x,z=self.sight
                if t-when<2400 and math.hypot(x-s['x'],z-s['z'])<48:
                    self.h.agent.roam.heading=math.degrees(math.atan2(s['x']-x,z-s['z']))
        return self.phase

    def scout(self,obs,s,t):
        # Store a rough location only. A new visual check is required to strike.
        for d in self.h.vision(obs['pov']):
            if wolf(d) or d['score']<.75 or d['crop_prey']<.75:continue
            if background(obs['pov'],int(d['cx']),int(d['cy'])):continue
            yaw=math.radians(s['yaw']+offset(d['cx']))
            self.sight=t,s['x']-5*math.sin(yaw),s['z']+5*math.cos(yaw)
            break

    def travel(self,obs,s,t,unarmed=False):
        im=obs['pov']
        low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        row=dict(tick=t,xyz=[s[k] for k in 'xyz'],yaw=s['yaw'],pitch=s['pitch'],air=s['air'])
        def move(name,turn=0,tilt=0,**kw):
            row['action']=name
            return row,dict(camera=np.clip([tilt,turn],[-18,-30],[18,30]).astype(np.float32)/4,**kw)
        if s['air']<300:return move('surface',tilt=-15,forward=1,jump=1)
        hazard=self.hazard.hazard(low,s,t,row)
        if hazard:return move('avoid',30,back=1)
        if unarmed:
            self.h.now=t
            self.h.xyz=tuple(row['xyz'])
            self.h.s=s
            self.h.view=im
            self.h.horses=self.h.skipped=self.h.cross_reject=self.h.rejected=0
            self.h.pitch=s['pitch']
            self.h.check.wolves=[]
            self.h.blocked=[]
            det=self.h.detect(im)
            opts=[d for d in det if not wolf(d) and d['score']>=.65 and d['obj']>=.29
                  and not background(im,int(d['cx']),int(d['cy']))]
            if opts and not self.h.check.wolves:
                d=max(opts,key=lambda x:x['score'])
                row['target']=d
                x,y,u,v=d['box']
                if x<=64<u and y<=64<v and in_reach(d) and t-self.last_swing>=12:
                    self.last_swing=t
                    return move('unarmed',attack=1)
                dx=offset(d['cx'])
                return move('follow',.65*dx,.6*offset(d['cy']),forward=int(abs(dx)<22))
        self.roam.watch(t,s,0,0)
        if t==0:self.roam.heading=s['yaw']
        return self.roam.step(low,s,row)

    def act(self,obs,env,t,s):
        p=self.phase
        if p in ('explore','wood') and t%16==0:self.scout(obs,s,t)
        if p in ('wood','craft','tools'):
            low=dict(obs,pov=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA))
            decision=not self.wood.queue
            action=self.wood(low,env)
            return action,self.wood.pending,{} if decision else None
        action=env.action_space.no_op()
        if p=='eat':
            if s['hand'] not in MEAT_ITEMS:
                action['equip']=next(k for k in MEAT_ITEMS if s[k]>0)
                return action,'equip_meat',{}
            if self.first_use is None:self.first_use=t
            if s['food']<20 or t-self.first_use<4:
                action.update(use=1,sneak=1)
                return action,'eat',{} if t==self.first_use or t%8==0 else None
            low=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            if s['air']<300 or self.hazard.hazard(low,s,t,{}):
                action.update(jump=1,forward=int(s['air']<300),camera=np.array([0,6],np.float32))
            else:
                # Keep moving on a compact arc. Turn more sharply at walls.
                if not hasattr(self,'exercise_pos') or t%12==0:
                    pos=s['x'],s['z']
                    self.blocked=math.dist(pos,getattr(self,'exercise_pos',pos))<.6
                    self.exercise_pos=pos
                action.update(forward=1,jump=1,sprint=1,
                              camera=np.array([np.clip(6-s['pitch'],-8,8),10 if self.blocked else 3],np.float32))
                if s['y']>=78 and shore_features(low)[0]>.2:action.update(sneak=1,jump=0,sprint=0)
            return action,'sprint_jump' if action.get('sprint') else 'wait_hunger',dict(saturation=s['saturation']) if t%16==0 else None
        i=(t-self.started)%4
        if i==0 or self.motion is None:
            if p=='hunt' and s['wooden_sword']:
                self.row,self.motion=self.h.choose(obs,t)
            else:
                self.row,self.motion=self.travel(obs,s,t,p=='hunt')
                self.h.view=obs['pov']
                self.h.terrain(self.row,self.motion)
        action.update(self.motion)
        if i:action.update(attack=0,equip='none')
        if i>=self.row.get('walk_ticks',4):action['forward']=0
        return action,self.row['action'],self.row if not i else None

def run(seed,controller=Joint,out=OUT,env_factory=make_env):
    require_java8()
    a=controller()
    dest=out/str(seed)
    dest.mkdir(exist_ok=True)
    assert not any(x.stat().st_size for x in dest.iterdir())
    env=env_factory(seed,action_repeat=1,strip_reward=True,resolution=(128,128))
    try:
        obs=env.reset()
        view=AgentEnvView(env)
        observer=Observer(obs)
        s=observer.last
        observer.tasks['explore']=TaskTracker(get_task('explore'))
        observer.tasks['explore'].start(s,observer.mem)
        frames=[]
        ticks=[]
        done=False
        info={}
        t=0
        with (dest/'trace.jsonl').open('w',buffering=1) as f:
            while not done and a.advance(t,s,'placed' in observer.all_ticks)!='end':
                assert set(obs)<={'pov','inventory','equipped_items','life_stats','location_stats'}
                obs=dict(obs,pov=np.ascontiguousarray(obs['pov']))
                action,name,detail=a.act(obs,view,t,s)
                if detail is not None:
                    print(json.dumps(dict(tick=t,phase=a.phase,macro=name,state=record(s),detail=detail),
                                     default=lambda x:np.asarray(x).tolist()),file=f)
                    if a.phase!='eat' or action.get('attack') or t%64==0:
                        frames.append(obs['pov'].copy())
                        ticks.append(t)
                obs,_,done,info=env.step(action)
                prev=s
                s=observer.step(obs,name,done,action)
                t+=1
                if name=='eat' and (s['meat']<prev['meat'] or s['food']>prev['food']):a.ate=True
                if s['log']>=4:observer.all_ticks.setdefault('log4',t)
                if s['meat']>0:observer.all_ticks.setdefault('meat',t)
                if a.ate:observer.all_ticks.setdefault('ate',t)
                if t%400==0:print('PROGRESS',seed,t,a.phase,s['log'],s['life'],flush=True)
        np.savez_compressed(dest/'frames.npz',frames=frames,ticks=ticks)
        result=dict(seed=seed,ticks=t,done=bool(done),transitions=a.events,marks=observer.marks(),
                    times=observer.all_ticks,final=record(s),limits=a.limits)
        # Reporting only. No info, rewards or tracker scores enter the policy.
        if 'survival_steps' in info:
            result['episode']=dict(seed=int(seed),survival_steps=int(info['survival_steps']),
                survived_day=bool(info['survived_day']),alive=bool(info['alive']),
                life=float(s['life']),food=float(s['food']))
        result['skills']={k:dict(score=float(v.score),success=bool(v.success),
                                 horizon=v.task.horizon,goal=v.task.success_key)
                          for k,v in observer.tasks.items()}
        if hasattr(a,'summary'):result.update(a.summary(t,s))
        write_json(dest/'result.json',result)
        print('RESULT',seed,t,observer.all_ticks,flush=True)
    finally:env.close()

if __name__=='__main__':
    if '--worker' in sys.argv:
        run(int(sys.argv[sys.argv.index('--worker')+1]))
    elif '--check' in sys.argv:
        guard()
        a=Joint()
        print('LOADED',a.wood.learned_wood_only,MEAT_ITEMS)
        from check_active import obs
        from benchmark_wood import snapshot
        o=obs(np.zeros((128,128,3),np.uint8))
        o['inventory']={}
        o['equipped_items']['mainhand']['type']='air'
        s=snapshot(o)
        assert a.advance(0,s,False)=='explore'
        assert a.advance(1600,s,False)=='wood'
        assert a.advance(2400,s,False)=='hunt'
        a.travel(o,s,2400,True)
        assert a.advance(6000,s,False)=='end'
        a=Joint()
        s.update(dist=33,log=3)
        assert a.advance(200,s,False)=='wood'
        s['log']=4
        assert a.advance(650,s,False)=='craft'
        assert a.advance(750,s,True)=='tools'
        s.update(wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword')
        assert a.advance(800,s,True)=='hunt'
        s.update(meat=1,beef=1,food=18)
        assert a.advance(850,s,True)=='eat'
        a.ate=True
        assert a.advance(890,s,True)=='end'
        print('CHECK_OK')
    else:
        guard()
        OUT.mkdir(exist_ok=True)
        gate=json.loads((OUT/'11/result.json').read_text())
        assert all(x['reason']=='success' for x in gate['transitions'][:5])
        assert gate['marks']['eat']['ate']<=LIMITS['eat']
        for seed in EVAL_SEEDS:
            guard()
            if (OUT/str(seed)/'result.json').exists():continue
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
