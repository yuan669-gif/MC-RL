"""No real Minecraft, training or saved model changes."""
import json,cv2
from joint_night import FullDay,Rules,LocalAgent,ROOT,torch,Observer
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView
from day_chain import record

def frame(obs):
    assert 'privileged' not in obs
    obs['pov']=cv2.resize(obs['pov'],(128,128))
    return obs

def smoke(cls):
    env=MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
    obs=frame(env.reset())
    view=AgentEnvView(env)
    agent=cls()
    state=Observer(obs)
    # Start just before the night handoff, without inventory or tower fixtures.
    env.ticks=state.mem.ticks=11000
    t=11000
    done=False
    while not done:
        s=state.last
        assert agent.advance(t,s,False)=='night'
        action,name,detail=agent.act(obs,view,t,s)
        assert not (s['hand']=='wooden_sword' and action['attack'])
        obs,_,done,info=env.step(action)
        frame(obs)
        state.step(obs,name,done,action)
        t+=1
    r=agent.summary(t,state.last)
    evidence=dict(mode=cls.__name__,night=r['night'],times=state.marks()['survive_day'],
                  end=t,life=state.last['life'])
    print(json.dumps(evidence))
    assert r['reached_day'] and r['night']['stay400'] and 'shelter' in evidence['times']
    assert bool(r['night']['dapg_actions'])==cls.use_dapg
    return evidence

def check():
    torch.set_num_threads(2)
    evidence=[smoke(x) for x in (FullDay,Rules)]
    env=MockSurviveEnv(seed=921,action_repeat=1,privileged=False)
    agent=LocalAgent()
    for _ in range(2):
        o=frame(env.reset())
        v=AgentEnvView(env)
        action=agent(o,v)
        assert agent.tick==1 and agent.bot.night.anchor is None and isinstance(action,dict)
        assert set(action)<=set(env.action_space.no_op())
    a=agent.bot
    s=agent.observer.last
    s.update(wooden_pickaxe=1,hand='wooden_pickaxe',stick=1)
    a.phase='mine'
    a.mine_start=5900
    assert a.advance(10999,s,True)=='mine'
    assert a.advance(11000,s,True)=='night'
    s.update(air=200)
    assert a.act(o,v,11000,s)[1]=='surface'
    s.update(air=300,food=17,meat=1,beef=1)
    assert a.act(o,v,11001,s)[1]=='equip_meat'
    (ROOT/'route3/mock_night.json').write_text(json.dumps(evidence,indent=2))
    print('NIGHT_OK')
if __name__=='__main__':check()
