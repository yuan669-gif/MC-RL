"""Numerical and teacher-side checks without a training run."""
from audit import ppo,expert,torch,np
from types import SimpleNamespace
from collections import defaultdict
from unittest.mock import patch


def check():
    torch.set_num_threads(1)
    adv,ret=ppo.compute_gae([1,2,4],[0,1,2],[0,1,0],3,1,1)
    np.testing.assert_allclose(adv,[3,1,5])
    np.testing.assert_allclose(ret,[3,2,7])
    n=12
    logits=torch.zeros(n,3,requires_grad=True)
    mask=torch.ones(n,3,dtype=torch.bool)
    mask[:,2]=False
    labels=torch.tensor([0]*8+[1,2,-1,41])
    args=(logits,torch.zeros(n),mask,torch.zeros(n,dtype=torch.long),
          torch.full((n,),-np.log(2)),torch.ones(n),torch.ones(n))
    def loss(y,c):
        return ppo.ppo_loss(*args,y,.2,.5,.01,c)
    baseline,_=loss(labels,0)
    mixed,stat=loss(labels,.4)
    assert stat['bc_valid']==9 and stat['bc_invalid']==2
    assert abs(float((mixed-baseline).detach())-.4*np.log(2))<1e-6
    grad=torch.autograd.grad(mixed-baseline,logits)[0]
    assert grad[9:].abs().sum()==0 and grad[:,2].abs().sum()==0
    assert abs(float(grad[8,1]/grad[0,0])-np.sqrt(8))<1e-5
    ignored,_=loss(torch.full_like(labels,-1),1)
    assert torch.isfinite(ignored) and ignored.item()==baseline.item()
    agent=expert.Expert()
    agent.reset(SimpleNamespace(name='survive_day'))
    state=dict(life=20,air=300,dy=0,coal=0,stick=0,torch=0,log=0,planks=0,
               sky=1,wooden_sword=0,wooden_pickaxe=0)
    mem=SimpleNamespace(ticks=2030)
    tracker=SimpleNamespace(events=defaultdict(int),collected=defaultdict(int))
    def take(priv):
        return agent.survival_strategy(state,priv,mem,tracker,False)
    with patch.object(agent,'shelter',return_value='dig_down'),patch.object(agent,'chop_toward',return_value='chop'):
        assert take(dict(nearest_log=None))=='dig_down'
        assert take(dict(nearest_log=2))=='chop'
        assert take(dict(nearest_log=None))=='chop'
        state.update(coal=1,stick=1)
        assert take({})=='craft_torch'
    print('DAPG_OK',stat)


if __name__=='__main__':check()
