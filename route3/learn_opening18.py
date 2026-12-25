"""Opening actor-critic. No implicit training run. Use only fresh on-policy decisions for PPO."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from student_opening import ACTIONS,FEATURES
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'upstream'))
import mc_rl
mc_rl.__path__.insert(0,str(HERE/'code/mc_rl'))
from mc_rl.models import ActorCritic
from mc_rl.imitation import bc_step
from mc_rl.ppo import compute_gae,ppo_loss

def actor():
    return ActorCritic(len(FEATURES),len(ACTIONS),arch='mlp',vec_hidden=64)

def tensors(vec,mask):
    return dict(vec=torch.as_tensor(np.asarray(vec),dtype=torch.float32),
                mask=torch.as_tensor(np.asarray(mask),dtype=torch.bool))

def load(paths):
    parts=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            assert tuple(f['feature_names'])==FEATURES and tuple(f['action_names'])==ACTIONS
            assert set(f['groups'].tolist())=={int(path.parent.name)}
            parts.append({k:f[k] for k in ('groups','vec','labels','mask','actions')})
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def fit_bc(train,validation,epochs,seed=0,balanced=False):
    # Fixed epochs, validation reports only. Do not select by held-out score.
    assert not set(train['groups'])&set(validation['groups'])
    assert epochs>0 and set(train['labels'])==set(range(len(ACTIONS)))
    torch.manual_seed(seed)
    net=actor()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    counts=np.bincount(train['labels'],minlength=len(ACTIONS))
    weights=torch.ones(len(ACTIONS))
    if balanced:
        # Uniform class sampling, not per-minibatch weighting of a rare class
        # that is missing from most batches.
        ids=[np.flatnonzero(train['labels']==a) for a in range(len(ACTIONS))]
    rng=np.random.RandomState(seed)
    for epoch in range(epochs):
        losses=[]
        perm=rng.permutation(len(train['labels']))
        if balanced:
            classes=rng.randint(len(ACTIONS),size=len(perm))
            for a,available in enumerate(ids):
                perm[classes==a]=rng.choice(available,size=int((classes==a).sum()),replace=True)
        for i in range(0,len(perm),128):
            ix=perm[i:i+128]
            losses.append(bc_step(net,opt,tensors(train['vec'][ix],train['mask'][ix]),
                                  torch.tensor(train['labels'][ix],dtype=torch.long),weights))
        print('epoch',epoch+1,'loss',float(np.mean(losses)),flush=True)
    net.eval()
    with torch.no_grad():
        pred=net(tensors(validation['vec'],validation['mask']))[0].argmax(1).numpy()
    matrix=np.zeros((len(ACTIONS),len(ACTIONS)),int)
    np.add.at(matrix,(validation['labels'],pred),1)
    return net,matrix

class Acting:
    def __init__(self,net,sample=False):
        self.net=net.eval()
        self.sample=sample
        self.rollout=[]
    @torch.no_grad()
    def __call__(self,vec,mask):
        logits,v=self.net(tensors([vec],[mask]))
        if not self.sample:return int(logits.argmax(1).item())
        dist=torch.distributions.Categorical(logits=logits)
        a=dist.sample()
        self.rollout.append((vec.copy(),mask.copy(),a.item(),dist.log_prob(a).item(),v.item()))
        return int(a.item())

def transition_rewards(states,ticks):
    # Local opening objective. Each log and distance increment pays once.
    # Use cumulative maxima so oscillation or lost inventory cannot farm progress.
    assert len(states)==len(ticks) and np.all(np.diff(ticks)>0)
    logs=np.maximum.accumulate([min(4,s['log']) for s in states])
    distance=np.maximum.accumulate([min(32,s['dist']) for s in states])
    life=np.array([s['life'] for s in states])
    return (2*np.diff(logs)+np.diff(distance)/16+np.minimum(0,np.diff(life))
            -.001*np.diff(ticks)).astype(np.float32)

def update_online(policy,optimizer,rewards,labels,*,terminal,bootstrap,bc_coef):
    """Single on-policy sequence. Terminal means end of opening task, not tick truncation."""
    assert policy.sample and len(policy.rollout)>1 and len(rewards)==len(policy.rollout)==len(labels)
    assert bc_coef>=0 and (not bc_coef or np.all(np.asarray(labels)>=0))
    arr=list(zip(*policy.rollout))
    vec,mask,actions,oldlog,values=map(np.array,arr)
    done=np.zeros(len(rewards),np.float32)
    done[-1]=terminal
    adv,ret=compute_gae(rewards,values,done,bootstrap,.99,.95)
    x=tensors(vec,mask)
    logits,v=policy.net(x)
    loss,stats=ppo_loss(logits,v,x['mask'],torch.LongTensor(actions),torch.FloatTensor(oldlog),
                        torch.FloatTensor(adv),torch.FloatTensor(ret),torch.LongTensor(labels),.2,.5,.01,bc_coef)
    if not torch.isfinite(loss):raise FloatingPointError()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.net.parameters(),.5)
    optimizer.step()
    policy.rollout.clear()
    return stats

def test():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    policy=Acting(actor(),True)
    opt=torch.optim.SGD(policy.net.parameters(),lr=0.)
    before=[p.detach().clone() for p in policy.net.parameters()]
    states=[dict(log=l,dist=d,life=20) for l,d in [(0,0),(0,2),(0,0),(0,2),(1,3)]]
    r=transition_rewards(states,list(range(5)))
    assert r[1]<0 and r[2]<0 and r[3]>1
    for coef in (0.,.5):
        for i in range(4):policy(np.ones(len(FEATURES),np.float32)*i,np.array([False,True,True]))
        stats=update_online(policy,opt,r,[1,2,2,1],terminal=True,bootstrap=0,bc_coef=coef)
        assert abs(stats['approx_kl'])<1e-5 and ('bc_loss' in stats)==bool(coef)
    assert all(torch.equal(p,q) for p,q in zip(before,policy.net.parameters()))
    print('PASS opening actor, non-repeating progress reward, PPO, DAPG, zero optimizer movement')
if __name__=='__main__':test()
