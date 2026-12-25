"""Surface safety and paired wood-only diagnostics. No additional sensors."""
import math
from joint_chain import Chain,HERE,guard,run,EVAL_SEEDS,sys,subprocess,np,json,torch,cv2

OUT=HERE/'native_128/wood_ab09'
OLD=OUT.parent/'joint08'
SEEDS=(11,149,211,401,23)

def hot(frame):
    r,g,b=frame[50:,12:-12].astype(np.int16).transpose(2,0,1)
    mask=(r>180)&(g>50)&(g<190)&(r*10>g*13)&(b<60)
    if mask.sum()<80:mask[:34]=False
    if mask.sum()<14:return False
    return bool(cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:,4].max()>=10)

class Safety:
    detect_heat=staticmethod(hot)

    def __init__(self):
        self.hp=None
        self.last_sun=None
        self.until=0
        self.kind=None
        self.dark=0
        self.heights=[]

    def reflex(self,frame,s,t,hunt):
        hit=self.hp is not None and s['life']<self.hp
        self.heights=[(i,y) for i,y in self.heights if t-i<=32]+[(t,s['y'])]
        if hit and self.hp-s['life']<=1 and max(y for _,y in self.heights)-s['y']>=2.5:
            hit=False
        self.hp=s['life']
        if s['air']<300:
            self.until=self.dark=0
            return
        yaw=s['yaw']
        lit=s['sky']>.5 and s['light']>=12
        if lit:self.last_sun=(s['x'],s['z'],t)
        dim=(hunt and s['sky']<.5 and s['light']<=11 and
             frame[40:90,30:98].mean()<(51 if s['light']>7 else 58))
        self.dark=self.dark+1 if dim else 0
        if self.detect_heat(frame):
            if self.kind!='lava_turn' or t>=self.until or abs((self.heading-yaw+180)%360-180)<10:
                self.heading=yaw+120
                self.kind='lava_turn'
            self.until=t+22
        elif hit and (t>=self.until or self.kind!='lava_turn'):
            if t>=self.until or self.kind!='flee':self.heading=yaw+150
            self.kind='flee'
            self.until=t+64
        elif t>=self.until and self.dark>=3:
            self.heading=yaw+165
            if self.last_sun:
                x,z,when=self.last_sun
                if t-when<160 and math.hypot(s['x']-x,s['z']-z)>.5:
                    self.heading=math.degrees(math.atan2(s['x']-x,z-s['z']))
            self.kind='daylight'
            self.until=t+44
            self.dark=0
        if t>=self.until:return
        delta=(self.heading-yaw+180)%360-180
        turn=abs(delta)>12 or self.kind=='lava_turn'
        return self.kind,dict(camera=np.clip([5-s['pitch'],delta],-7.5,7.5).astype(np.float32),
                              sneak=int(turn),forward=int(not turn),jump=int(not turn),sprint=int(not turn))

class Safe(Chain):
    use_trunk=False
    def __init__(self):
        super().__init__()
        self.safety=Safety()
        self.interventions={}

    def act(self,obs,env,t,s):
        reflex=self.safety.reflex(obs['pov'],s,t,self.phase=='hunt')
        if reflex:
            name,keys=reflex
            self.motion=None
            self.wood.queue.clear()
            action=env.action_space.no_op()
            action.update(keys)
            self.interventions[name]=self.interventions.get(name,0)+1
            # Braking has no turn target and may precede the first turn.
            heading=s['yaw'] if name=='landing_brake' else self.safety.heading
            return action,name,dict(heading=heading) if t%4==0 else None
        return super().act(obs,env,t,s)

    def summary(self,t,s):
        return dict(super().summary(t,s),safe_ticks=self.interventions,use_trunk=self.use_trunk)

def pose(folder):
    with (folder/'trace.jsonl').open() as f:s=json.loads(next(f))['state']
    return {k:s[k] for k in ('x','y','z','yaw','pitch')}

def fixed(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import AgentStartPlacement
    start=pose(OLD/str(seed))
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):return [AgentStartPlacement(**start)]
    spec=Field(world_seed=seed,resolution=resolution)
    return SurviveDayWrapper(spec.make(),action_repeat=action_repeat,strip_reward=strip_reward,max_episode_steps=24000)

class Probe(Safe):
    def advance(self,t,s,placed):
        if t>=2400 or s['log']>=3:
            self.logs2400=max(self.logs2400,int(s['log']))
            if s['log']>=3:self.third=t
            return 'end'
        return super().advance(t,s,placed)

def check():
    for mode in (False,True):
        Probe.use_trunk=mode
        a=Probe()
        a.wood.reset()
        assert hasattr(a,'vision')==mode
        assert hasattr(a.wood.batch_cue,'look')==mode
    for seed in (401,11):
        folder=OLD/str(seed)
        safe=Safety()
        seen={}
        with np.load(folder/'frames.npz') as f:frames=dict(zip(f['ticks'],f['frames']))
        for row in map(json.loads,(folder/'trace.jsonl').read_text().splitlines()):
            t=row['tick']
            if t not in frames:continue
            result=safe.reflex(frames[t],row['state'],t,row['phase']=='hunt')
            if result:seen.setdefault(result[0],t)
        print(seed,seen)
        if seed==401:
            assert seen.get('flee')!=56
            assert seen['daylight']<3800 and seen['lava_turn']<4444
            assert hot(frames[4400]) and hot(frames[4432])
        else:assert seen['flee']==1240
    print('CHECK_OK')

def report():
    rows=[]
    for seed in SEEDS:
        pair={}
        for mode in ('off','on'):
            folder=OUT/mode/str(seed)
            r=json.loads((folder/'result.json').read_text())
            pair[mode]=dict(start=pose(folder),logs=int(r['final']['log']),first=r['times'].get('log1'),
                            third=r['third_tick'],calls=r['trunk_checks'],guided=r['trunk_guided'])
        assert pair['off']['calls']==0
        rows.append(dict(seed=seed,paired=pair['off']['start']==pair['on']['start'],**pair))
    valid=[r for r in rows if r['paired']]
    totals={k:sum(r[k]['logs']>=3 for r in valid) for k in ('off','on')}
    result=dict(rows=rows,three=totals,recommend='on' if len(valid)==len(SEEDS) and totals['on']>totals['off'] else 'off')
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2))
    print('COMPARISON',result)

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:
        i=sys.argv.index('--worker')
        seed,mode=int(sys.argv[i+1]),sys.argv[i+2]
        Probe.use_trunk=mode=='on'
        run(seed,Probe,OUT/mode,fixed)
    elif '--check' in sys.argv:check()
    else:
        for seed in SEEDS:
            assert seed in EVAL_SEEDS
            for mode in ('off','on'):
                parent=OUT/mode
                parent.mkdir(exist_ok=True,parents=True)
                if (parent/str(seed)/'result.json').exists():continue
                guard()
                job=seed*10+int(mode=='on')
                print('START',job,seed,mode,flush=True)
                subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed),mode],check=True)
                guard()
                print('CLOSED',job,seed,mode,flush=True)
        report()
