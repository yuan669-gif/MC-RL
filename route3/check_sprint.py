"""Exercise integrated skills in one process. No Minecraft, no updates."""
from pathlib import Path
import json
import numpy as np
from sprint_day import Candidate, StumpCut
from joint_night import torch, LocalAgent
from check_night import MockSurviveEnv,AgentEnvView,Observer,frame
from check_active import obs
from benchmark_wood import snapshot


def main():
    torch.set_num_threads(1)
    bot=Candidate()
    assert isinstance(bot.wood.batch,StumpCut) and bot.wood.pick_target==1
    assert bot.night.policy is None
    env=MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
    view=AgentEnvView(env)
    o=frame(env.reset())
    state=Observer(o)
    for t in range(16):
        s=state.last
        assert bot.advance(t,s,False)=='explore'
        a,n,d=bot.act(o,view,t,s)
        o,_,done,_=env.step(a)
        frame(o)
        state.step(o,n,done,a)
    s=state.last
    assert bot.advance(1600,s,False)=='wood'
    bot.act(o,view,1600,s)
    assert bot.advance(1750,dict(s,log=3),False)=='craft'
    assert bot.advance(1790,dict(s,log=3),True)=='tools'
    s.update(wooden_sword=1,wooden_pickaxe=1,stick=1,hand='wooden_sword')
    o['inventory']=dict(wooden_sword=1,wooden_pickaxe=1,stick=1)
    o['equipped_items']['mainhand']['type']='wooden_sword'
    assert bot.advance(1840,s,True)=='hunt'
    for t in range(1840,1852):bot.act(o,view,t,s)
    assert bot.advance(6000,s,True)=='mine'
    for t in range(6000,6010):bot.act(o,view,t,s)
    env.ticks=state.mem.ticks=11000
    for t in range(11000,11400):
        s=state.last
        assert bot.advance(t,s,False)=='night'
        a,n,d=bot.act(o,view,t,s)
        o,_,done,_=env.step(a)
        frame(o)
        state.step(o,n,done,a)
        if bot.night.confirmed:break
    print('FULL_MOCK',bot.summary(t,state.last)['night']['confirmed'])
    env.close()
    v=Path(__file__).parent/'coal/arms01/bc/149'
    with np.load(v/'frames.npz') as f:
        rgb=f['frames'][list(f['ticks']).index(150)]
    bot=Candidate()
    bot.phase='wood'
    o=obs(rgb)
    o['inventory']={}
    o['equipped_items']['mainhand']['type']='air'
    s=snapshot(o)
    s.update(dist=0,food=20,air=300,pitch=-5,log=0)
    for t in range(1601,1622):
        a,n,d=bot.act(o,view,t,s)
        if d:print('WOOD_FRAME',t,n,d.get('near_score'))
        if n=='chop':break
    assert n=='chop'
    print('SPRINT_OK')


if __name__=='__main__':main()
