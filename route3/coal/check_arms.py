"""CPU-only checks for the three ablation arms, with no Minecraft or updates."""
import json
import tempfile
from pathlib import Path
from run_arms import ARMS,policy,signature,torch
from check_night import MockSurviveEnv,AgentEnvView,Observer,frame,record
from report_arms import trace


def check(arm,sha):
    agent=policy(arm,sha)()
    env=MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
    obs=frame(env.reset())
    view=AgentEnvView(env)
    state=Observer(obs)
    env.ticks=state.mem.ticks=11000
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'trace.jsonl'
        with path.open('w') as f:
            for t in range(11000,11400):
                s=state.last
                assert agent.advance(t,s,False)=='night'
                action,name,detail=agent.act(obs,view,t,s)
                if detail is not None:
                    print(json.dumps(dict(tick=t,phase='night',state=record(s),
                                          macro=name,detail=detail)),file=f)
                obs,_,done,_=env.step(action)
                frame(obs)
                state.step(obs,name,done,action)
                if agent.night.confirmed:break
        result=agent.summary(t,state.last)
        _,decisions=trace(path,arm,result['night'])
        assert bool(decisions)==(arm!='rules') and not result['night']['fusion']
        assert not result['night']['cases_sha'] and not result['night']['bc_sha']
        assert result['arm']==arm and result['dapg']==(arm=='dapg')
        print('ARM_OK',arm,len(decisions),agent.night.confirmed)
    env.close()


if __name__=='__main__':
    torch.set_num_threads(1)
    sha=signature()['version_sha']
    for arm in ARMS:check(arm,sha)
