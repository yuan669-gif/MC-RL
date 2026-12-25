"""Offline decisions only. No environment rollout, optimizer or weight update."""
import json
from collections import Counter
import numpy as np
from joint_night import ROOT,torch
from wood_recovery import RecoveryDay
from night import Night
from shelter_memory import DATA,demos,adjust
from refuge import Refuge
from mc_rl.macros import MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView
from check_night import frame
from day_chain import Observer


def replay(folder):
    r=Refuge()
    with np.load(folder/'frames.npz') as saved:
        frames=saved['frames']
        ticks=saved['ticks']
    idx=0
    with (folder/'trace.jsonl').open() as stream:
        for line in stream:
            d=json.loads(line)
            t=d['tick']
            if t>=2400 or d['phase'] not in ('explore','wood'):break
            while idx<len(ticks) and ticks[idx]<t:idx+=1
            if idx>=len(ticks) or ticks[idx]!=t:continue
            s=d['state']
            # Sampled frames, not every game tick. Check visual eligibility
            # independently of the real-time landing/braking state machine.
            r.observe(frames[idx],s,t)
            r.action(d['macro'],t)
            if r.candidate(s,t):
                return dict(eligible=t,coastal=r.evidence.get('shore_detected'))
    return dict(eligible=None,coastal=r.evidence.get('shore_detected'))


@torch.no_grad()
def compare():
    cases=json.loads(DATA.read_text())
    p=ROOT/'project/mc_hw/runs/full_run/demo/demo_0.npz'
    with np.load(p) as d:
        vectors,frames=d['vec'],d['pov']
    policies={m:Night(m).policy for m in ('dapg','bc')}
    counts=Counter()
    for seed,success,steps in demos():
        if not success:continue
        held={k:v for k,v in cases.items() if k!=seed}
        for i,depth,truth in steps:
            allowed=['sneak']
            if depth<3:allowed.append('dig_down')
            if depth>=2:allowed.append('seal_above')
            assert truth in allowed
            counts[truth]+=1
            outputs={}
            for name,model in policies.items():
                out,_=model(dict(vec=torch.tensor(vectors[i:i+1]),pov=torch.tensor(frames[i:i+1])))
                scores={x:float(out[0,MACRO_INDEX[x]]) for x in allowed}
                outputs[name]=scores
                counts[name+'_'+truth]+=int(max(scores,key=scores.get)==truth)
                if name=='dapg':
                    revised=adjust(scores,depth,held)
                    counts['adjusted_'+truth]+=int(max(revised,key=revised.get)==truth)
            combo=adjust(outputs['dapg'],depth,held,outputs['bc'] if depth>=3 else None)
            counts['combined_'+truth]+=int(max(combo,key=combo.get)==truth)
    return dict(counts)


def boundaries():
    env=MockSurviveEnv(seed=9315,action_repeat=1,privileged=False)
    o=frame(env.reset())
    view=AgentEnvView(env)
    state=Observer(o).last
    state.update(sky=1,air=300,y=64,life=20,x=.5,z=.5,pitch=0,log=0)
    def after_exploration():
        bot=RecoveryDay()
        bot.phase='wood'
        bot.started=1600
        bot.events.append(dict(phase='explore',start=0,end=1600,reason='timeout'))
        return bot
    b=after_exploration()
    water=np.zeros((128,128,3),np.uint8)
    water[:,:,2]=180
    for t in range(1760):b.refuge.observe(water,state,t)
    assert not b.refuge.candidate(dict(state,air=299),1760)
    assert not b.refuge.candidate(dict(state,log=1),1760)
    assert not b.refuge.candidate(state,1759)
    assert not b.refuge.ready(state,1760,True)
    assert b.refuge.braking is None
    shore=Refuge()
    beach=water.copy()
    beach[70:]=[225,210,160]
    for t in range(201):shore.observe(beach,state,t)
    assert shore.coastal
    for yaw in range(0,360,30):
        pic=beach if yaw!=90 else np.full_like(water,[62,114,37])
        shore.coast(pic,dict(state,pitch=12,yaw=yaw),210+yaw//30,{})
    assert shore.bearing==90
    assert shore.coast(beach,dict(state,pitch=12,yaw=90),223,{})[0]['forward']
    assert shore.coast(water,dict(state,air=240),224,{})[1]=='surface'
    for t in range(225,1640):shore.observe(beach,state,t)
    assert not shore.candidate(state,1639)
    assert shore.candidate(state,1640)
    assert not shore.candidate(dict(state,crafting_table=1),1640)
    assert not shore.candidate(dict(state,planks=1),1640)
    shore.action('tree_step',1640)
    assert not shore.coastal and not shore.candidate(state,1641)
    sparse=Refuge()
    sand=np.full_like(water,[225,210,160])
    for t in range(1400,2021):sparse.observe(sand,state,t)
    assert not sparse.candidate(state,2019) and sparse.candidate(state,2020)
    b.refuge.action('tree_step',1750)
    assert not b.refuge.candidate(state,1760)
    b.refuge.last_tree=-10000
    coast=Refuge()
    coast.samples.extend(b.refuge.samples)
    coast.stable=5
    coast.dry_places.append((3.5,.5))
    down=dict(state,pitch=90)
    assert not coast.ready(down,1760,False) and coast.seeking
    for t in range(1760,1766):coast.prepare(sand,down,t,{})
    assert not coast.inspect and coast.goal==(3.5,.5)
    coast.prepare(sand,down,1801,{})
    assert (3.5,.5) in coast.tried
    assert not coast.ready(down,2180,False) and coast.expired
    assert not coast.seeking
    ground=dict(o,pov=np.full_like(water,[70,124,49]))
    edge=Refuge()
    edge.stable=5
    overhang=dict(state,x=.299,z=.5,pitch=90,yaw=-90)
    for t in range(1640,1651):
        a,name,_=edge.prepare(ground['pov'],overhang,t,{})
    assert name=='refuge_back' and a['back'] and a['sneak'] and not edge.inspect
    assert edge.evidence['edge_retries']==1
    for t in range(1651,1657):
        a,name,_=edge.prepare(ground['pov'],dict(overhang,x=-.5),t,{})
    assert name=='refuge_ready' and edge.inspect
    state['pitch']=90
    for t in range(1760,1767):
        phase=b.advance(t,state,False)
        if t<1766:assert b.act(ground,view,t,state)[1] in ('refuge_brake','refuge_ready')
    assert phase=='night' and b.reason=='barren_ground'
    for logs,action,deadline in ((2,'chop',3360),(1,'chop',3480),(0,'pickup',3480),(0,'verify',3480)):
        b=after_exploration()
        if action=='chop':b.wood.pending=action
        else:b.wood.batch.phase=action
        assert b.advance(3200,dict(state,log=logs),False)=='wood'
        assert b.limits['wood']==deadline
    b=after_exploration()
    assert b.advance(3200,state,False)!='wood' and b.limits['wood']==3200
    assert sum(e['phase']=='wood' for e in b.events)==1
    n=b.night
    s=dict(state,coal=1,stick=1,torch=0)
    assert n.act(o,view,11064,s)[1]=='craft_torch'
    s.update(coal=0,stick=0,torch=4,pitch=60,sky=0,y=61)
    n.anchor=(.5,64,.5)
    n.mem.sealed=1
    n.act(o,view,11065,s)
    assert n.act(o,view,11066,s)[1]=='place_torch'
    n.act(o,view,11067,dict(s,torch=3))
    assert n.lit and n.torch_times['placed']==11067
    assert n.act(o,view,11068,dict(s,air=250))[1]=='surface'
    blocked=Night('rules')
    blocked.adaptive=True
    blocked.anchor=(.5,64,.5)
    a,name,_=blocked.act(o,view,2100,dict(state,y=61,hand='air',dirt=0,cobblestone=0))
    assert name=='wall_material' and a['sneak'] and not a['forward']
    with_dirt=dict(o,inventory=dict(o['inventory'],dirt=1))
    assert blocked.act(with_dirt,view,2101,dict(state,y=61,dirt=1))[1]=='seal_above'
    env.close()


if __name__=='__main__':
    torch.set_num_threads(2)
    boundaries()
    print('BOUNDARIES_OK',flush=True)
    stats=compare()
    print('EXPERT_REPLAY',stats,flush=True)
    roots=list((ROOT/'route3/coal/full01').glob('[0-9]*/result.json'))
    roots+=list((ROOT/'experiments/hunt_20261214/native_128').glob('joint*/23/result.json'))
    roots+=list((ROOT/'route3/coal/refuge01').glob('23/result.json'))
    log={str(p.parent.relative_to(ROOT)):replay(p.parent) for p in sorted(roots)}
    print('BARREN_START',log,flush=True)
    (ROOT/'route3/refuge_checks.json').write_text(json.dumps(dict(expert=stats,eligibility=log),indent=2))
