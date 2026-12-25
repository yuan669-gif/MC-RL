"""Straight exploration and bounded early harvesting. Serial fixed-spawn diagnostics."""
import math
from joint_safe import Safe,run,fixed,pose,HERE,sys,torch,np,subprocess,json,guard
from joint_forest import angle
OUT=HERE/'native_128/route10'
WOOD=(149,23,211,401,11)
MINE=(76031,76033,76032)

class Course:
    def __init__(self,yaw):
        self.main=yaw
        self.until=0
        self.previous=None
        self.stalls=0
        self.offset=0
        self.failures=0
        self.best=0

    def steer(self,t,s):
        pos=s['x'],s['z']
        if s['dist']>self.best+3:
            self.best=s['dist']
            self.failures=0
        if self.previous and t-self.previous[0]<=5 and math.dist(pos,self.previous[1])<.105:
            self.stalls+=1
        else:self.stalls=0
        if self.stalls>=4:
            self.offset=(60,-60,90,-90)[self.failures%4]
            self.failures+=1
            self.until=t+40
            self.stalls=0
        target=self.main+(self.offset if t<self.until else 0)
        turn=angle(target-s['yaw'])
        walk=abs(turn)<=24
        self.previous=(t,pos) if walk else None
        return turn,walk

class Route(Safe):
    use_trunk=True
    def __init__(self):
        super().__init__()
        self.course=None
        self.last_gain=0
        self.logs=0

    def travel(self,obs,s,t,unarmed=False):
        if self.phase!='explore' or s['air']<300:
            return super().travel(obs,s,t,unarmed)
        delta,walk=self.course.steer(t,s)
        row=dict(tick=t,xyz=[s[k] for k in 'xyz'],yaw=s['yaw'],pitch=s['pitch'],air=s['air'],
                 action='explore' if walk else 'turn',heading=self.course.main,
                 detour=t<self.course.until,blocked=self.course.stalls)
        camera=np.clip([8-s['pitch'],delta],[-18,-30],[18,30]).astype(np.float32)/4
        return row,dict(camera=camera,forward=int(walk),jump=int(walk))

    def act(self,obs,env,t,s):
        if self.course is None:self.course=Course(s['yaw'])
        if s['log']>self.logs:
            self.logs=s['log']
            self.last_gain=t
        if self.early and self.phase=='explore':
            age=t-self.early['start']
            idle=t-max(self.last_gain,self.early['start'])
            cutting=self.wood.batch.active or self.wood.pending=='chop'
            limit=(200 if s['log'] else 160)+(128 if cutting else 0)
            if (idle>=limit or age>=800 or t>=1280) and not getattr(self.wood.batch,'protect_pickup',False):
                self.early.update(stop=t,logs=int(s['log']),reason='resume_course')
                self.early=None
                self.wood.queue.clear()
                if self.wood.batch.active:self.wood.batch._finish('resume_course',s)
                self.motion=None
        result=super().act(obs,env,t,s)
        if self.phase=='explore' and result[1] in ('lava_turn','flee'):
            # Avoid steering straight back into the hazard when the reflex ends.
            self.course=Course(self.safety.heading)
        return result

class Short(Route):
    def advance(self,t,s,placed):
        if t>=2400 or s['log']>=3:
            self.logs2400=max(self.logs2400,int(s['log']))
            if s['log']>=3:self.third=t
            return 'end'
        return super().advance(t,s,placed)

def check():
    a=Course(0)
    s=dict(x=0,z=0,dist=0,yaw=0)
    for t in range(0,20,4):turn,walk=a.steer(t,s)
    assert turn==60 and not walk
    assert a.steer(60,dict(s,yaw=60))[0]==-60
    r=Short()
    assert r.use_trunk
    r.wood.reset()
    print('ROUTE_OK')

def report():
    result={}
    for seed in WOOD+MINE:
        d=OUT/str(seed)
        r=json.loads((d/'result.json').read_text())
        if seed in WOOD:
            old=OUT.parent/'wood_ab09/on'/str(seed)
            assert pose(d)==pose(old)
            def metrics(x):
                return [x['marks']['explore'].get('dist32'),x['times'].get('log1'),x['times'].get('log3')]
            result[seed]=dict(previous=metrics(json.loads((old/'result.json').read_text())),current=metrics(r))
        else:
            result[seed]=r['marks']
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2))
    print('COMPARISON',result)

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:
        seed=int(sys.argv[sys.argv.index('--worker')+1])
        assert seed in WOOD
        run(seed,Short,OUT,fixed)
    elif '--check' in sys.argv:check()
    else:
        OUT.mkdir(exist_ok=True)
        for seed in (149,23,76031,76033,76032,211,401,11):
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            script=HERE/('mine_entry.py' if seed in MINE else 'route10.py')
            print('START',seed,script.name,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',str(script),'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
        report()
