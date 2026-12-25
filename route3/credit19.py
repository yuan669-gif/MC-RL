"""Offline numerical audit. Does not launch a game or call optimizer.step."""
import numpy as np

def timed_gae(rewards,values,spans,terminal,bootstrap,gamma=.99,lam=.95):
    """One episode segment only. Rewards already discounted INSIDE each option.
    gamma and lambda are per tick. The duration includes any low-level steps.
    For an external takeover, cut before it and bootstrap from the handoff state.
    """
    r,v,k=map(lambda x:np.asarray(x,dtype=np.float64),(rewards,values,spans))
    if r.shape!=v.shape or v.shape!=k.shape or r.ndim!=1 or not len(r):raise ValueError('shape')
    if not np.isfinite([r,v,k]).all() or not np.isfinite(bootstrap):raise ValueError('finite')
    if (k<1).any() or (k!=k.astype(int)).any():raise ValueError('spans')
    if not (0<=gamma<=1 and 0<=lam<=1):raise ValueError('discount')
    adv=np.zeros_like(v)
    future=0 if terminal else float(bootstrap)
    carry=0.
    for i in reversed(range(len(r))):
        delta=r[i]+gamma**k[i]*future-v[i]
        carry=delta+(gamma*lam)**k[i]*carry
        future=v[i]
        adv[i]=carry
    return adv,adv+v

def discounted_intervals(tick_rewards,bounds,gamma=.99):
    b=np.asarray(bounds)
    if b.ndim!=1 or len(b)<2 or b[0]!=0 or b[-1]!=len(tick_rewards) or not np.issubdtype(b.dtype,np.integer) or np.any(np.diff(b)<=0):raise ValueError('decision boundaries')
    return np.array([np.dot(tick_rewards[i:j],gamma**np.arange(j-i)) for i,j in zip(b,b[1:])])

def main():
    from event19 import HERE,torch,checkpoint,project
    from learn_opening18 import tensors,compute_gae,ppo_loss
    import json
    torch.set_num_threads(1)
    for end in (True,False):
        v=[.2,.4,.3]
        r=[1.,-.1,.5]
        base=compute_gae(r,v,[0,0,int(end)],.7,.99,.95)
        got=timed_gae(r,v,[1,1,1],end,.7)
        assert np.allclose(base,got)
        flat=np.arange(10)*.15
        bounds=[0,4,6,10]
        local=discounted_intervals(flat,bounds)
        _,ret=timed_gae(local,v,np.diff(bounds),end,.7,lam=1.)
        ref=[sum(.99**j*a for j,a in enumerate(flat[i:]))+(.7*.99**(10-i) if not end else 0) for i in bounds[:-1]]
        assert np.allclose(ret,ref)
    # Verify likelihood consistency, gradient terms and masks with artificial data.
    net=checkpoint(HERE/'event19'/'bc0.pt').act.net
    torch.manual_seed(8)
    batch=tensors(project(np.zeros((32,22),dtype='f')),np.tile([False,True,True],(32,1)))
    before=[p.detach().clone() for p in net.parameters()]
    lines=[]
    for temp in (1.,1.5):
        logits,v=net(batch)
        logits=logits/temp
        dist=torch.distributions.Categorical(logits=logits.detach().masked_fill(~batch['mask'],-torch.inf))
        a=dist.sample()
        assert (a!=0).all()
        old=dist.log_prob(a)
        grads=[]
        for coef in (0.,.2):
            # Deliberately disagree with BC on a synthetic example.
            loss,stats=ppo_loss(logits,v,batch['mask'],a,old,torch.linspace(-1,1,32),torch.zeros(32),torch.full((32,),2),.2,.5,.01,coef)
            assert abs(stats['approx_kl'])<1e-5 and ('bc_loss' in stats)==bool(coef)
            grads.append(torch.autograd.grad(loss,logits,retain_graph=True)[0])
            assert (grads[-1][:,0]==0).all()
        delta=(grads[1]-grads[0]).norm().item()
        assert delta>0
        lines.append([temp,stats['approx_kl'],delta])
    assert all(torch.equal(a,b) for a,b in zip(before,net.parameters()))
    counts=[]
    for path in sorted((HERE/'event19_live').glob('*/student.npz')):
        with np.load(path) as z:
            t=z['ticks'];d=np.diff(t)
            counts.append([int(path.parent.name),len(t),int((d>1).sum()),int(d.max()),int((d-1).sum())])
    result=dict(timed_gae_checked=True,weights_unchanged=True,temperature_kl_gradient_delta=lines,
        fields=['seed','choices','gaps','longest_span','intervening_ticks'],coverage=counts)
    (HERE/'event19'/'credit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()

