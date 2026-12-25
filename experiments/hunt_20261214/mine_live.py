"""Paired mining diagnostics. No privileged handlers or teacher imports."""
from mine_bc01 import MiningBC,ACTIONS,decode,DATA,OUT,HERE,np,torch,sys,json,Counter
from mc_rl.features import EpisodeMemory,snapshot,vectorize
from mc_rl.tasks import TASK_INDEX
import hashlib,subprocess
sys.path.append(str(HERE.parents[1]))
from run_wood_navigation import guard
SHA='dd5461f1101e937dafd803d7244c1979e24bb9bc00c0b67cac03d94819ca0bdf'
VAL=(76033,76038)

class Frozen:
    def __init__(self):
        file=OUT/'best.pt'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==SHA
        ck=torch.load(file,map_location='cpu',weights_only=True)
        assert ck['metrics']['epoch']==32 and tuple(ck['config']['val'])==VAL
        assert ck['config']['actions']==ACTIONS and ck['config']['repeat']==4
        self.net=MiningBC()
        self.net.load_state_dict(ck['model'])
        self.net.eval().requires_grad_(False)
        self.h=None

    @torch.no_grad()
    def predict(self,im,s):
        x=torch.from_numpy(np.array(im,copy=True))[None,None]
        v=torch.from_numpy(vectorize(s,TASK_INDEX['torch']))[None,None]
        y,z,self.h=self.net(x,v,self.h)
        k=int(y.argmax())
        mag=int(z.argmax())
        name=ACTIONS[k]+(str((mag+1)*5) if k>=8 else '')
        return name,decode(k,mag),y.softmax(-1)[0,0].tolist()

    def choose(self,im,s,t):
        name,act,probs=self.predict(im,s)
        return name,act,dict(raw=name,probs=probs)

def run(seed,policy,out):
    from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero import handlers as h
    require_java8()
    torch.set_num_threads(2)
    bot=policy()
    picks=getattr(bot,'picks',1)
    budget=getattr(bot,'budget',2600)
    assert seed in VAL
    src=DATA/('route10' if seed==76033 else 'mine_collect04')/str(seed)
    with (src/'trace.jsonl').open() as f:r=json.loads(next(f))
    start=dict(zip('xyz',r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            items=[dict(type='wooden_pickaxe',quantity=1) for _ in range(picks)]
            return [h.AgentStartPlacement(**start),h.SimpleInventoryAgentStart(
                items+[dict(type='stick',quantity=1)])]
    env=SurviveDayWrapper(Field(seed,resolution=(64,64)).make(),action_repeat=4,strip_reward=True)
    try:
        d=out/str(seed)
        d.mkdir()
        obs=env.reset()
        mem=EpisodeMemory()
        mem.observe(snapshot(obs))
        frames=[]
        marks={}
        counts=Counter()
        fields='x y z pitch yaw life air hand wooden_pickaxe stick dirt cobblestone coal torch light'.split()
        with (d/'trace.jsonl').open('x',buffering=1) as f:
            for t in range(0,budget,4):
                assert set(obs)<={'pov','inventory','location_stats','life_stats','equipped_items'}
                s=snapshot(obs,mem)
                if t==0:
                    assert all(abs(s[k]-v)<.01 for k,v in start.items()),s
                    assert s['wooden_pickaxe']==picks and s['stick']==1 and not s['coal'],s
                if not s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and not(s['coal'] or s['torch']):
                    marks['no_pickaxe']=t
                    break
                im=obs['pov'].copy()
                frames.append(im)
                name,keys,extra=bot.choose(im,s,t)
                counts[name]+=1
                a=env.action_space.no_op()
                a.update(keys)
                print(json.dumps(dict(tick=t,action=name,keys=keys,state={k:s[k] for k in fields},**extra),
                                 default=lambda x:np.asarray(x).tolist()),file=f)
                obs,_,done,info=env.step(a)
                mem.ticks=env.steps
                after=snapshot(obs,mem)
                mem.observe(after)
                if s['wooden_pickaxe']==2 and after['wooden_pickaxe']==1:
                    marks.setdefault('first_loss',mem.ticks)
                if 'first_loss' in marks and after['hand']=='wooden_pickaxe':
                    marks.setdefault('reserve_active',mem.ticks)
                if mem.ticks==2600:
                    print('AT_2600',seed,after['cobblestone'],after['coal'],after['wooden_pickaxe'],flush=True)
                for k in ('cobblestone','coal','torch'):
                    if after[k]:marks.setdefault(k,mem.ticks)
                if keys.get('place')=='torch' and after['torch']<s['torch']:marks['placed']=mem.ticks
                if done or 'placed' in marks:break
        np.savez_compressed(d/'frames.npz',frames=frames)
        result=dict(seed=seed,ticks=mem.ticks,marks=marks,actions=counts,sha=SHA,start=start,
                    policy=policy.__name__,life=after['life'],done=bool(done),picks=picks,budget=budget)
        (d/'result.json').write_text(json.dumps(result,indent=2))
        print('RESULT',result,flush=True)
    finally:env.close()

def main(policy,folder):
    out=DATA/folder
    if '--worker' in sys.argv:
        run(int(sys.argv[-1]),policy,out)
        return
    out.mkdir(exist_ok=True)
    for seed in VAL:
        if (out/str(seed)/'result.json').exists():continue
        guard()
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',sys.argv[0],'--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)

if __name__=='__main__':main(Frozen,'mine_frozen01')
