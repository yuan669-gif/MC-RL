"""Concurrent exploration objective with a bounded early wood opportunity."""
from joint_next import (Next,Outward,HERE,run,guard,EVAL_SEEDS,sys,subprocess,cv2,np,shore_features,lava_pixels,angle)
OUT=HERE/'native_128/joint05'

class SwimOut(Outward):
    def __init__(self):
        super().__init__()
        self.wet=[]
        self.until=-1
    def step(self,frame,state,row):
        water,canopy=shore_features(frame)
        t=row['tick']
        if water<=.20 or state['y']>64.5 or state['life']<12 or lava_pixels(frame)>=10:
            self.wet.clear()
            self.until=-1
        elif t>=self.until:
            self.wet.append((water-.00025*canopy,state['yaw']))
            self.wet=self.wet[-16:]
            if len(self.wet)>=12 and all(any(abs(angle(y-a))<=18 for _,y in self.wet)
                                         for a in range(0,360,30)):
                self.escape=min(self.wet)[1]
                self.until=t+88
                self.wet.clear()
                self.reset()
        if t<self.until:
            delta=angle(self.escape-state['yaw'])
            row.update(action='swim_out',water=water)
            cam=np.clip([-5-state['pitch'],delta],[-15,-30],[15,30]).astype(np.float32)/4
            return row,dict(camera=cam,jump=1,forward=int(abs(delta)<22))
        return super().step(frame,state,row)

def opportunity(frame,cue):
    water,_=shore_features(frame)
    if water>.18 or lava_pixels(frame)>=10:return None
    r,g,b=frame[10:32,6:58].astype(float).transpose(2,0,1)
    leafy=((g>1.15*r)&(g>1.45*b)&(g>13)&(g<140)).mean()
    target=cue.first_target(frame,close_range=True)
    if target and target['width']>=4 and target['height']>=8 and (
            target.get('canopy',0)>.18 or leafy>.11 or target.get('material',0)>.28):
        return 'trunk'
    if leafy>.32:return 'canopy'

class Forest(Next):
    def __init__(self):
        super().__init__()
        self.roam=SwimOut()
        self.roam.reset()
        self.early=None
        self.used=False
        self.history=[]

    def advance(self,t,s,placed):
        before=self.phase
        # Keep an in-flight chop when the distance objective is reached.
        saved=list(self.wood.queue) if self.early and before=='explore' and (s['dist']>=32 or t>=1600) else []
        result=super().advance(t,s,placed)
        if before=='explore' and self.phase!='explore':
            if self.early:self.early.update(stop=t,logs=int(s['log']))
            self.early=None
            if self.phase=='wood' and saved:self.wood.queue[:]=saved
        if before!='hunt' and self.phase=='hunt' and self.sight:
            # Relocate.watch otherwise clears the selected bearing on the first
            # hunt tick, since the global clock is already beyond its idle limit.
            for roam in (self.h.agent.roam,self.roam):
                roam.heading=self.h.agent.roam.heading
                roam.active=True
                roam.last_good=t
        return result

    def early_signal(self,frame):
        return opportunity(frame,self.wood.batch_cue)

    def recent_approach(self,t):
        return False

    def act(self,obs,env,t,s):
        if self.phase=='explore' and not self.used and t<800 and t%8==0 and s['air']==300 and abs(s['pitch'])<20:
            frame=cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            signal=self.early_signal(frame)
            if signal:
                self.used=True
                self.early=dict(start=t,signal=signal)
                self.history.append(self.early)
                self.motion=None
        if self.early:
            age=t-self.early['start']
            committed=age>=480 and (self.wood.batch.active or self.wood.pending in ('chop','tree_step') or self.recent_approach(t))
            if s['log']>=self.log_target or (age>=480 and not s['log'] and (not committed or age>=640)
                    and not getattr(self.wood.batch,'protect_pickup',False)):
                self.early.update(stop=t,logs=int(s['log']))
                self.early=None
                self.wood.queue.clear()
                self.motion=None
                self.roam.reset()
            else:
                self.phase='wood'
                try:
                    action,name,row=super().act(obs,env,t,s)
                    if row is not None:row.update(skill='early_wood',signal=self.early['signal'])
                    return action,name,row
                finally:self.phase='explore'
        return super().act(obs,env,t,s)

    def summary(self,t,s):
        return dict(super().summary(t,s),early_wood=self.history)

def check():
    from check_active import obs
    from benchmark_wood import snapshot
    class Action:
        def no_op(self):return {}
    class View:
        action_space=Action()
        action_repeat=1
    a=Forest()
    swim=SwimOut()
    swim.reset()
    blue=np.full((64,64,3),(25,50,180),dtype=np.uint8)
    for i in range(12):
        state=dict(x=0,z=0,y=63,yaw=i*30,pitch=8,life=20)
        swim.watch(i*4,state,0,0)
        row,motion=swim.step(blue,state,dict(tick=i*4))
    assert row['action']=='swim_out' and motion['jump']
    assert swim.step(blue,state,dict(tick=140))[0]['action']!='swim_out'
    view=View()
    o=obs(np.zeros((128,128,3),np.uint8))
    o['inventory']={}
    o['equipped_items']['mainhand']['type']='air'
    s=snapshot(o)
    s.update(air=300,dist=0,log=0,meat=0,pitch=0)
    assert a.advance(0,s,False)=='explore'
    for seed in (11,23,149,211,401):
        with np.load(OUT.parent/'joint04'/str(seed)/'frames.npz') as data:
            frames=data['frames'][:32:2]
        signals=[opportunity(cv2.resize(f,(64,64),interpolation=cv2.INTER_AREA),a.wood.batch_cue) for f in frames]
        print('REPLAY',seed,signals)
        if seed==149:
            k=next(i for i,v in enumerate(signals) if v)
            o['pov']=frames[k]
            _,_,row=a.act(o,view,k*8,s)
            assert row['skill']=='early_wood'
            assert a.phase=='explore'
            s['dist']=33
            assert a.advance(k*8+1,s,False)=='wood'
    a.locations=[(400,3.,8.)]
    s.update(x=0,z=0,log=4,wooden_pickaxe=1,wooden_sword=1,hand='wooden_sword')
    assert a.advance(1000,s,True)=='hunt'
    roam=a.h.agent.roam
    prior=roam.heading
    roam.watch(1000,s,0,0)
    assert prior is not None and roam.heading==prior
    print('FOREST_OK')

if __name__=='__main__':
    if '--worker' in sys.argv:run(int(sys.argv[sys.argv.index('--worker')+1]),Forest,OUT)
    elif '--check' in sys.argv:check()
    else:
        guard()
        check()
        OUT.mkdir(exist_ok=True)
        for seed in (149,211,11,401,23):
            assert seed in EVAL_SEEDS
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
