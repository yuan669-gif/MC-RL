"""Candidate only. No mining teacher imports or privileged inputs."""
from joint_day import (Joint,FourLogs,Relocate,HERE,guard,run,MEAT_ITEMS,shore_features,
                       math,np,cv2,sys,subprocess,EVAL_SEEDS,angle)
from wood_exploration import Exploration,lava_pixels

OUT=HERE/'native_128/joint04'

class Outward(Relocate):
    def step(self,frame,state,row):
        pos=state['x'],state['z']
        if not hasattr(self,'origin'):self.origin=pos
        return super().step(frame,state,row)
    def survey_bonus(self,frame,pos,yaw):
        a=math.radians(yaw)
        ahead=pos[0]-12*math.sin(a),pos[1]+12*math.cos(a)
        gain=math.dist(ahead,self.origin)-math.dist(pos,self.origin)
        return .085*gain+.001*shore_features(frame)[1]

class FindTrees(Exploration):
    def __init__(self):
        super().__init__()
        self.next_scan=208
    def search(self,frame,state,tick,last_gain,probe):
        # Start surveying sooner on a fruitless first approach only.
        return super().search(frame,state,tick,last_gain if last_gain>0 else -432,probe)
    def view_score(self,frame,pos,yaw,water,canopy):
        score=super().view_score(frame,pos,yaw,water,canopy)
        r,g,b=frame[12:31,15:49].astype(float).transpose(2,0,1)
        crown=((g>1.15*r)&(g>1.55*b)&(g>20)).mean()
        return score+850*crown-600*((r>g)&(g>b)&(r>175)).mean()

class SearchLogs(FourLogs):
    def reset(self):
        super().reset()
        self.exploration=FindTrees()

class Meal:
    def __init__(self):
        self.start=None
        self.retry=0
        self.before=None
        self.completed=[]
        self.restore=None

    def ready(self,t,s):
        return t>=self.retry and s['air']>=300 and s['food']<20 and s['meat']>0

    def update(self,t,s):
        if self.start is None:return
        meat,food=self.before
        if s['meat']<meat or s['food']>food:
            self.completed.append([self.start,t])
            self.retry=t+6
        elif t-self.start>=64 or s['air']<300 or not s['meat']:
            self.retry=t+32
        else:return
        self.start=None

    def interrupt(self,t,s,action):
        self.update(t,s)
        if self.ready(t,s):
            item=next((k for k in MEAT_ITEMS if s.get(k,0)>0),None)
            if item is None:return
            if self.start is None:
                self.start=t
                self.before=s['meat'],s['food']
                self.restore=s['hand'] if s['hand'] in ('wooden_sword','wooden_pickaxe') else None
            if s['hand'] not in MEAT_ITEMS:
                action.update(equip=item)
                return action,'equip_meat',{}
            action.update(use=1,sneak=1)
            return action,'eat',{}
        if self.restore and s['air']>=300:
            item,self.restore=self.restore,None
            if s['hand']!=item and s.get(item):
                action.update(equip=item)
                return action,'restore_tool',{}

class Next(Joint):
    limits=dict(explore=1600,wood=3200,craft=3600,tools=4200,hunt=6000)
    def __init__(self):
        super().__init__()
        self.roam=Outward()
        self.roam.reset()
        self.wood.__class__=SearchLogs
        self.meal=Meal()
        self.locations=[]
        self.logs2400=0
        self.sprints=0
        self.handoff=None
        self.had_meat=False

    def scout(self,obs,s,t):
        super().scout(obs,s,t)
        if self.sight and self.sight[0]==t:
            _,x,z=self.sight
            self.locations=[p for p in self.locations if math.hypot(x-p[1],z-p[2])>3][-31:]
            self.locations.append((t,float(x),float(z)))

    def advance(self,t,s,placed):
        self.meal.update(t,s)
        if t<=2400:self.logs2400=max(self.logs2400,int(s['log']))
        self.had_meat |= bool(s['meat'])
        if self.phase!='end':
            if self.phase!='hunt':
                recent=[p for p in self.locations if t-p[0]<2400 and math.hypot(p[1]-s['x'],p[2]-s['z'])<48]
                self.sight=min(recent,key=lambda p:math.hypot(p[1]-s['x'],p[2]-s['z'])+.006*(t-p[0]),default=None)
            super().advance(t,s,placed)
        if self.phase=='end':
            if t<7200 and self.meal.ready(t,s):return 'interrupt'
            self.handoff=dict(tick=t,pickaxe=bool(s['wooden_pickaxe']),food=float(s['food']),
                              meat_obtained=self.had_meat,ate=bool(self.meal.completed))
        return self.phase

    def act(self,obs,env,t,s):
        meal=self.meal.interrupt(t,s,env.action_space.no_op())
        if meal:
            self.motion=None
            self.wood.queue.clear()
            return meal
        action,name,detail=super().act(obs,env,t,s)
        search=(self.phase=='wood' and name in ('forward','forward_jump')
                and not self.wood.batch.active and not self.wood.probe.get('first_target')
                and not self.wood.probe.get('first_target_action') and not self.wood.probe.get('water_recovery'))
        if ((self.phase=='explore' and name=='explore') or search) and action.get('forward') and not action.get('sneak'):
            frame=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            if s['food']>6 and s['air']==300 and abs(s['pitch'])<18 and shore_features(frame)[0]<.16 and lava_pixels(frame)<10:
                action.update(sprint=1,jump=1)
                self.sprints+=1
        if detail is not None:
            detail=dict(detail,sprint=bool(action.get('sprint')),distance=float(s['dist']))
            if self.phase=='wood':
                detail.update(wood_action=self.wood.probe.get('first_target_action'),
                              route=self.wood.probe.get('explore'),target=self.wood.probe.get('first_target'))
        return action,name,detail

    def summary(self,t,s):
        return dict(mining_handoff=self.handoff,meals=self.meal.completed,prey_estimates=self.locations,
                    peak_logs_by_2400=self.logs2400,sprint_ticks=self.sprints)

def check():
    from check_active import obs
    from benchmark_wood import snapshot
    o=obs(np.zeros((128,128,3),np.uint8))
    o['inventory']={}
    s=snapshot(o)
    a=Next()
    s.update(food=20,air=300,log=0,meat=0,dist=0)
    assert a.advance(0,s,False)=='explore'
    assert a.travel(o,s,0)[0]['action']=='explore'
    s.update(dist=33)
    assert a.advance(320,s,False)=='wood'
    a.wood.reset()
    assert isinstance(a.wood.exploration,FindTrees)
    assert a.advance(2400,s,False)=='wood'
    s.update(log=4)
    assert a.advance(2600,s,False)=='craft' and a.logs2400==0
    assert a.advance(2750,s,True)=='tools'
    s.update(wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword')
    assert a.advance(2800,s,True)=='hunt'
    s.update(meat=1,beef=1)
    assert a.advance(2999,s,True)=='end' and a.handoff['tick']==2999
    s.update(food=18)
    assert a.advance(3000,s,True)=='interrupt'
    assert a.meal.interrupt(3000,s,{})[0]['equip']=='beef'
    s.update(hand='beef')
    assert a.meal.interrupt(3001,s,{})[0]['use']==1
    s.update(food=20,meat=0,beef=0)
    assert a.advance(3033,s,True)=='end' and a.handoff['ate']
    assert a.meal.interrupt(3033,s,{})[0]['equip']=='wooden_sword'
    print('CHECK_OK')

if __name__=='__main__':
    if '--worker' in sys.argv:run(int(sys.argv[sys.argv.index('--worker')+1]),Next,OUT)
    elif '--check' in sys.argv:
        guard()
        check()
    else:
        guard()
        OUT.mkdir(exist_ok=True)
        for seed in (11,23,149,211,401):
            assert seed in EVAL_SEEDS
            if (OUT/str(seed)/'result.json').exists():continue
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
