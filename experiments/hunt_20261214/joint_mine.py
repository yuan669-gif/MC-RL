"""Natural spawns, empty inventory, standard observations. Stop at torch or mining limit."""
from route11 import EdgeRoute
from joint_day import HERE,run,guard,EVAL_SEEDS,sys,subprocess,json,cv2,np,write_json
from mine_straight import Straight
from mine_live import SHA,torch,EpisodeMemory,snapshot
from survive_day.wrappers import action_for_repeat
from collections import Counter
import csv,io

OUT=HERE/'native_128/joint_mine01'
DEADLINE=12000

class JointMine(EdgeRoute):
    def __init__(self):
        super().__init__()
        self.wood.reset()
        self.miner=Straight()
        self.memory=EpisodeMemory()
        self.left=0
        self.mine_start=None
        self.ms={}
        self.max_picks=0
        self.peak_stone=0
        self.reason=None
        self.last_place=None
        self.previous_picks=0
        self.actions=Counter()

    def advance(self,t,s,placed):
        self.max_picks=max(self.max_picks,int(s['wooden_pickaxe']))
        self.peak_stone=max(self.peak_stone,int(s['cobblestone']))
        if self.phase!='mine':
            phase=super().advance(t,s,placed)
            if phase!='end':return phase
            if not s['wooden_pickaxe']:
                self.reason='no_pickaxe'
                return 'end'
            self.phase='mine'
            self.mine_start=t
            self.started=t
            self.handoff.update(picks=int(s['wooden_pickaxe']),sticks=int(s['stick']))
            print('MINE_START',self.handoff,flush=True)
        self.meal.update(t,s)
        for item in ('cobblestone','coal','torch'):
            if s[item]:self.ms.setdefault(item,t)
        if self.previous_picks>=2 and s['wooden_pickaxe']==1:self.ms.setdefault('first_loss',t)
        if 'first_loss' in self.ms and s['hand']=='wooden_pickaxe':self.ms.setdefault('reserve_active',t)
        self.previous_picks=s['wooden_pickaxe']
        if self.last_place and s['torch']<self.last_place:
            self.ms['placed']=t
            self.reason='placed'
        elif t>=(DEADLINE if getattr(self,"extended_return",False) else min(DEADLINE,self.mine_start+Straight.budget)):self.reason='budget'
        elif not s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and not (s['coal'] or s['torch']):
            self.reason='picks_exhausted'
        elif s['coal'] and not s['stick'] and not s['torch']:self.reason='no_stick'
        if self.reason:
            self.events.append(dict(phase='mine',start=self.mine_start,end=t,reason=self.reason))
            return 'end'
        return 'mine'

    def act(self,obs,env,t,s):
        if self.phase!='mine':return super().act(obs,env,t,s)
        action=env.action_space.no_op()
        reflex=self.safety.reflex(obs['pov'],s,t,False)
        if reflex:
            self.left=0
            name,keys=reflex
            self.interventions[name]=self.interventions.get(name,0)+1
            action.update(keys)
            self.miner.origin=None
            self.miner.replan()
            if self.miner.heading is not None and name!='landing_brake':
                self.miner.heading=round(self.safety.heading/90)*90
            return action,name,{} if t%4==0 else None
        meal=self.meal.interrupt(t,s,action)
        if meal:
            self.left=0
            return meal
        if self.left and self.keys.get('attack') and s['hand']!='wooden_pickaxe':self.left=0
        detail=None
        first=self.left==0
        if first:
            # Match BC training: new local origin, relative time and one observation per decision.
            dt=t-self.mine_start
            self.memory.ticks=dt
            self.memory.observe(snapshot(obs,self.memory))
            local=snapshot(obs,self.memory)
            im=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            self.name,self.keys,detail=self.miner.choose(im,local,dt)
            self.left=4
            self.actions[self.name]+=1
            detail.update(keys=self.keys)
        action.update(action_for_repeat(self.keys,first))
        self.left-=1
        if action.get('place')=='torch':self.last_place=s['torch']
        assert not action.get('attack') or s['hand']=='wooden_pickaxe'
        return action,self.name,detail

    def summary(self,t,s):
        return dict(super().summary(t,s),mining=dict(start=self.mine_start,
            stop=self.reason or 'episode_ended',times=self.ms,peak_picks=self.max_picks,
            peak_stone=self.peak_stone,actions=dict(self.actions),weights=SHA,budget=Straight.budget,
            deadline=DEADLINE))

def report():
    rows=[]
    for seed in EVAL_SEEDS:
        path=OUT/str(seed)/'result.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        times=r['times']
        m=r['mining']
        row=dict(seed=seed,ticks=r['ticks'],life=r['final']['life'],explore=r['marks']['explore'].get('dist32'),
                 logs2400=r['peak_logs_by_2400'],**{k:times.get(k) for k in
                 ('log1','log3','log4','placed','sword','pickaxe','meat','ate')})
        row['table_placed']=row.pop('placed')
        row.update(picks=m['peak_picks'],mine_start=m['start'],stone_count=m['peak_stone'],
                   **{k:m['times'].get(k) for k in ('cobblestone','coal','torch','placed')},stop=m['stop'])
        rows.append(row)
    if not rows:return
    counts={k:sum(row[k] is not None for row in rows) for k in ('explore','log1','log3','log4',
            'table_placed','sword','pickaxe','meat','ate','mine_start','cobblestone','coal','torch','placed')}
    counts['three_by_2400']=sum(row['logs2400']>=3 for row in rows)
    counts['dual']=sum(row['picks']>=2 for row in rows)
    write_json(OUT/'summary.json',dict(completed=len(rows),counts=counts,rows=rows))
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    try:(OUT/'progress.csv').write_bytes(buf.getvalue().encode('utf-8-sig'))
    except PermissionError:print('CSV busy; see summary.json',flush=True)
    print('TOTAL',len(rows),counts,flush=True)

def check():
    from check_active import obs
    from benchmark_wood import snapshot as surface
    class Space:
        def no_op(self):return {}
    class View:
        action_space=Space()
        action_repeat=1
    a=JointMine()
    o=obs(np.zeros((128,128,3),np.uint8))
    o['inventory']={}
    s=surface(o)
    s.update(dist=0,food=20,air=300)
    assert a.advance(0,s,False)=='explore'
    a.act(o,View(),0,s)
    s.update(dist=33,log=4)
    assert a.advance(500,s,False)=='craft'
    assert a.advance(600,s,True)=='tools'
    s.update(wooden_sword=1,wooden_pickaxe=2,stick=3,hand='wooden_sword')
    o['inventory']=dict(wooden_sword=1,wooden_pickaxe=2,stick=3)
    assert a.advance(800,s,True)=='hunt'
    s.update(meat=1,beef=1)
    assert a.advance(900,s,True)=='mine'
    assert a.act(o,View(),900,s)[0]['equip']=='wooden_pickaxe'
    assert a.act(o,View(),901,s)[0].get('equip')!='wooden_pickaxe'
    s.update(food=18)
    assert a.act(o,View(),902,s)[1]=='equip_meat'
    s.update(food=20,meat=0,beef=0,torch=4,hand='wooden_pickaxe')
    o['inventory'].update(torch=4)
    o['equipped_items']['mainhand']['type']='wooden_pickaxe'
    o['location_stats']=dict(pitch=60,yaw=a.miner.heading)
    a.meal.restore=None
    assert a.advance(939,s,True)=='mine'
    assert a.act(o,View(),939,s)[0]['place']=='torch'
    s['torch']=3
    assert a.advance(940,s,True)=='end'
    assert a.summary(940,s)['mining']['times']['placed']==940
    print('JOINT_MINE_OK',EVAL_SEEDS)

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:
        run(int(sys.argv[sys.argv.index('--worker')+1]),JointMine,OUT)
    elif '--check' in sys.argv:check()
    else:
        OUT.mkdir(exist_ok=True)
        for seed in EVAL_SEEDS:
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
            report()
        report()
