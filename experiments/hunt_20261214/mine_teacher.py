"""Isolated mining demonstration pilot. Privileged observations stay in the teacher."""
import json,sys,math,subprocess
from pathlib import Path
from collections import deque,Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'upstream'),str(ROOT)]
from mc_rl.privileged import grid_index,extract,GRID_CELLS,_build_handlers
from mc_rl.features import snapshot,EpisodeMemory,vectorize
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import EVAL_SEEDS
OUT=HERE/'native_128/mine_teacher01'
SEEDS=(76031,76032,76033)
DIR=((1,0),(-1,0),(0,1),(0,-1))
REPEAT=4

def wrap(x):return (x+180)%360-180

class Miner:
    def __init__(self):
        self.goal=None
        self.drop=None
        self.ignore={}
        self.visits=Counter()
        self.tries=Counter()
        self.attacking=None
        self.placed=False
        self.previous=0

    def choose(self,s,p,t):
        grid=p['grid']
        assert len(grid)==GRID_CELLS and grid.any()
        pos=tuple(math.floor(s[k]) for k in 'xyz')
        def cell(x,y,z):
            if abs(x)>10 or abs(z)>10 or y< -3 or y>5:return -1
            return int(grid[grid_index(x,y,z)])
        def absolute(v):return tuple(a+b for a,b in zip(pos,v))
        def relative(v):return tuple(a-b for a,b in zip(v,pos))
        def steer(yaw,pitch):
            for axis,delta in ((1,wrap(yaw-s['yaw'])),(0,pitch-s['pitch'])):
                if abs(delta)>3:
                    amt=30 if abs(delta)>22 else 15 if abs(delta)>10 else 5
                    cam=[0.,0.]
                    cam[axis]=math.copysign(amt,delta)/REPEAT
                    return ('yaw' if axis else 'pitch')+str(int(cam[axis]*REPEAT)),dict(camera=np.array(cam,np.float32))
        if s['air']<300:return 'surface',dict(forward=1,jump=1)
        if s['torch']:
            return steer(s['yaw'],60) or ('place_torch',dict(place='torch'))
        if s['coal'] and s['stick']:return 'craft_torch',dict(craft='torch')
        if s['hand']!='wooden_pickaxe':return 'equip_pickaxe',dict(equip='wooden_pickaxe')
        gain=int(s['coal']+s['cobblestone'])
        if gain>self.previous:self.drop=None
        elif self.attacking and cell(*relative(self.attacking))==1:
            self.drop=(self.attacking,t+40)
        self.attacking=None
        self.previous=gain
        self.visits[pos]+=1
        # BFS over dry, supported foot positions. Permit one block of elevation change.
        start=(0,0,0)
        q=deque([start])
        route={start:(0,None)}
        best=None
        frontier=None
        while q:
            v=q.popleft()
            x,y,z=v
            depth,first=route[v]
            world=absolute(v)
            score=math.hypot(x,z)+.4*y-.8*self.visits[world]-.15*depth
            if depth and (frontier is None or score>frontier[0]):frontier=(score,first)
            if self.drop and t<=self.drop[1] and world==self.drop[0] and depth:
                best=(-200,first,None)
                break
            for dx,dz in DIR:
                u,w=x+dx,z+dz
                if abs(u)>9 or abs(w)>9:continue
                for h in (y+1,y,y-1):
                    target=(u,h,w)
                    code=cell(*target)
                    if code not in (5,6) or (u==w==0 and h<0):continue
                    if code==5 and s['cobblestone']:continue
                    if self.ignore.get(absolute(target),0)>t:continue
                    if cell(u,h+1,w) in (7,8,9) or cell(u,h-1,w) in (7,8,1,-1):continue
                    if any(cell(u+a,h,w+b) in (7,8) for a,b in DIR):continue
                    cost=depth+.3*abs(h-y-1)-(100 if code==6 else 0)
                    if best is None or cost<best[0]:best=(cost,first,target)
                for h in (y,y+1,y-1):
                    nxt=(u,h,w)
                    if h< -2 or h>3 or nxt in route:continue
                    if cell(u,h-1,w) not in (2,4,5,6,9):continue
                    if cell(u,h,w)!=1 or cell(u,h+1,w)!=1:continue
                    if h>y and cell(x,y+2,z)!=1:continue
                    if h<y and cell(u,y+1,w)!=1:continue
                    if any(cell(u+a,h,w+b)==8 for a,b in DIR):continue
                    route[nxt]=(depth+1,first or nxt)
                    q.append(nxt)
        if best:
            _,step,target=best
        elif frontier:
            step,target=frontier[1],None
        else:
            return 'scan',dict(camera=np.array([0,30/REPEAT],np.float32))
        self.goal=absolute(target) if target else None
        if self.goal:
            self.tries[self.goal]+=1
            if self.tries[self.goal]>56:
                self.ignore[self.goal]=t+240
                self.tries[self.goal]=0
                return 'backoff',dict(sneak=1)
        x,y,z=absolute(step or target)
        dx,dz=x+.5-s['x'],z+.5-s['z']
        yaw=math.degrees(math.atan2(-dx,dz))
        if step:
            if abs(wrap(yaw-s['yaw']))>24:return steer(yaw,s['pitch'])
            return ('jump' if step[1]>0 else 'walk'),dict(forward=1,jump=int(step[1]>0))
        pitch=math.degrees(math.atan2(s['y']+1.62-y-.5,math.hypot(dx,dz)))
        aim=steer(yaw,pitch)
        if aim:return aim
        ray=p.get('ray') or {}
        if (ray.get('hit')=='block' and ray.get('distance',99)<3.6
                and ray.get('type')=={5:'stone',6:'coal_ore'}[cell(*target)]):
            self.attacking=self.goal
            return 'chop',dict(attack=1,sneak=1)
        self.ignore[self.goal]=t+80
        return 'recheck',dict(sneak=1)

def pilot(seed,teacher=Miner,out=OUT,budget=1600,start=None):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    require_java8()
    assert seed in SEEDS and seed not in EVAL_SEEDS
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            inventory=h.SimpleInventoryAgentStart([dict(type='wooden_pickaxe',quantity=1),dict(type='stick',quantity=1)])
            return [inventory] if start is None else [h.AgentStartPlacement(**start),inventory]
        def create_observables(self):
            return super().create_observables()+[c() for c in _build_handlers()]
    dest=out/str(seed)
    dest.mkdir()
    env=SurviveDayWrapper(Field(seed,resolution=(64,64)).make(),action_repeat=REPEAT,strip_reward=True)
    try:
        agent=teacher()
        obs=env.reset()
        mem=EpisodeMemory()
        mem.observe(snapshot(obs))
        frames,vec,labels=[],[],[]
        marks={}
        with (dest/'trace.jsonl').open('x',buffering=1) as log:
            for t in range(0,budget,REPEAT):
                s=snapshot(obs,mem)
                if not t:assert s['wooden_pickaxe'] and s['stick'] and not s['coal']
                if getattr(agent,'stop_on_break',False) and t and not s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and not (s['coal'] or s['torch']):
                    marks['no_pickaxe']=t
                    break
                priv=extract(obs)
                name,override=agent.choose(s,priv,t)
                # Student archive contains only pre-action standard inputs and labels.
                frames.append(obs['pov'].copy())
                vec.append(vectorize(s,TASK_INDEX['torch']))
                labels.append(name)
                extra=agent.diagnostics(priv) if hasattr(agent,'diagnostics') else {}
                print(json.dumps(dict(tick=t,action=name,xyz=[s[k] for k in 'xyz'],goal=agent.goal,**extra,
                                      coal=s['coal'],stone=s['cobblestone'],torch=s['torch'],
                                      ray=priv.get('ray'),yaw=s['yaw'],pitch=s['pitch'],hp=s['life'],
                                      hand=s['hand'],pickaxe=s['wooden_pickaxe'],depth=mem.spawn[1]-s['y'],
                                      mode=getattr(agent,'mode','surface')),default=float),file=log)
                act=env.action_space.no_op()
                act.update(override)
                obs,_,done,_=env.step(act)
                mem.ticks+=REPEAT
                after=snapshot(obs,mem)
                mem.observe(after)
                for k in ('cobblestone','coal','torch'):
                    if after[k]:marks.setdefault(k,mem.ticks)
                if name=='place_torch' and after['torch']<s['torch']:marks['placed']=mem.ticks
                if done or 'placed' in marks:break
        np.savez_compressed(dest/'demo.npz',pov=frames,state=vec,action=labels)
        result=dict(seed=seed,fixture=['wooden_pickaxe','stick'],ticks=mem.ticks,marks=marks,actions=dict(Counter(labels)))
        (dest/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',result,flush=True)
    finally:env.close()

def check():
    g=np.ones(GRID_CELLS,np.int8)
    for x in range(-10,11):
        for z in range(-10,11):g[grid_index(x,-1,z)]=4
    g[grid_index(0,1,1)]=6
    g[grid_index(0,0,1)]=5
    s=dict(x=.5,y=0,z=.5,pitch=6,yaw=0,air=300,hand='air',torch=0,coal=0,stick=1,cobblestone=0)
    p=dict(grid=g,ray=dict(hit='block',type='coal_ore',distance=.6))
    a=Miner()
    assert a.choose(s,p,0)[0]=='equip_pickaxe'
    s['hand']='wooden_pickaxe'
    assert a.choose(s,p,4)[0]=='chop'
    g[grid_index(1,1,1)]=8
    assert Miner().choose(s,p,8)[0]!='chop'
    g[grid_index(1,1,1)]=1
    g[grid_index(0,1,1)]=1
    assert a.choose(s,p,12)[0]=='jump'
    s['coal']=1
    assert a.choose(s,p,16)[0]=='craft_torch'
    s.update(torch=4,pitch=60)
    assert a.choose(s,p,20)[0]=='place_torch'
    print('MINE_CHECK_OK')

if __name__=='__main__':
    if '--check' in sys.argv:check()
    elif '--worker' in sys.argv:pilot(int(sys.argv[-1]))
    else:
        from run_wood_navigation import guard
        check()
        OUT.mkdir(exist_ok=True)
        for seed in SEEDS:
            guard()
            if (OUT/str(seed)/'result.json').exists():continue
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
