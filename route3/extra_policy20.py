"""Isolated extracurricular opening experiment. No submission imports this file."""
from event19 import checkpoint,indices,HERE,torch,np
from context_bc18 import Context
from learn_opening18 import tensors,ppo_loss
from credit19 import timed_gae,discounted_intervals
from student_opening import selector

BC=HERE/'event19/bc0.pt'
class Trial:
    def __init__(self,arm,seed,train,previous=None):
        self.arm=arm
        self.train=train
        self.net=checkpoint(BC).act.net
        # New observation columns start with zero influence. Both arms and
        # the control have exactly the same initial legal logits before scaling.
        with torch.no_grad():
            self.net.vec[0].weight[:,[i for i in range(22) if i not in indices]]=0.
            self.net.pi.weight.div_(4.)
            self.net.pi.bias.div_(4.)
        self.opt=torch.optim.Adam(self.net.parameters(),lr=.0015)
        self.round=0
        if previous:
            c=torch.load(previous,map_location='cpu',weights_only=True)
            assert c['arm']==arm and c['excluded_from_submission']
            self.net.load_state_dict(c['net'])
            self.round=c['round']
            self.opt.load_state_dict(c['opt'])
        self.gen=torch.Generator().manual_seed(seed+30000)
        self.labels=[]
        self.actions=[]
        self.samples=[]
        self.ctx=Context('memory')
        self.last=-100
        self.reward=[]
        self.peak=0.
        self.logs=0
        self.hp=20.
        self.origin=None
        self.prev_tick=-1
    def observe(self,t,s):
        assert t==self.prev_tick+1
        self.prev_tick=t
        if self.origin is None:self.origin=(s['x'],s['z'])
        r=min(32.,float(np.hypot(s['x']-self.origin[0],s['z']-self.origin[1])))
        logs=min(4,int(s['log']))
        if t:
            self.reward.append(2*max(0,logs-self.logs)+max(0,r-self.peak)/16+
                    float(logs>=3>self.logs)+float(r>=32>self.peak)+min(0.,s['life']-self.hp)-.001)
        self.peak=max(self.peak,r)
        self.logs=max(logs,self.logs)
        self.hp=s['life']
    @torch.no_grad()
    def __call__(self,v,m):
        t=int(round(v[0]*1600))
        assert t==self.prev_tick
        x=self.ctx(v)
        x[1]=min(1.,x[1])
        gap=t-self.last
        self.last=t
        if self.samples and gap==1 and t-self.samples[-1][0]<8 and self.samples[-1][3]!=0:
            return self.samples[-1][3]
        logits,value=self.net(tensors([x],[m]))
        p=logits.softmax(1)
        a=int(torch.multinomial(p,1,generator=self.gen).item())
        self.samples.append((t,x,m,a,float(logits.log_softmax(1)[0,a]),value.item()))
        return a
    def attach(self,base):
        trial=self
        class Day(base):
            def __init__(self):
                super().__init__()
                self.opening=selector(trial.actions,trial,trial.train and trial.arm=='dapg')
                self.opening.goal=self.log_target
            def advance(self,t,s,placed):
                trial.observe(t,s)
                return super().advance(t,s,placed)
        return Day
    def finish(self,d,result):
        if result['ticks']==self.prev_tick+1:self.observe(result['ticks'],result['final'])
        assert result['ticks']==len(self.reward)
        stats=dict(arm=self.arm,train=self.train,decision_steps=len(self.samples),ticks=len(self.reward),
                   return_sum=sum(self.reward),peak=self.peak,logs=self.logs,
                   selector_calls=len(self.actions),gradient_steps=0,excluded_from_submission=True)
        if self.samples:
            t,x,m,a,logp,v=map(np.asarray,zip(*self.samples))
            lab={int(r[0]):r[3] for r in self.actions}
            y=np.array([lab[i] for i in t])
            assert np.all(y>=0) if self.train and self.arm=='dapg' else np.all(y==-1)
            # Stop credit at a handoff. A fresh sample is forced after any gap.
            ends=np.array([min(i+1,len(self.reward)) for i in t])
            for j,i in enumerate(t):
                while ends[j] in lab and ends[j]<(t[j+1] if j+1<len(t) else len(self.reward)):ends[j]+=1
            spans=ends-t
            rewards=np.array([np.dot(self.reward[i:e],.995**np.arange(e-i)) for i,e in zip(t,ends)])
            adv=np.zeros(len(t));ret=np.zeros(len(t))
            start=0
            for j,e in enumerate(ends):
                if j+1==len(t) or e!=t[j+1]:
                    sl=slice(start,j+1)
                    adv[sl],ret[sl]=timed_gae(rewards[sl],v[sl],spans[sl],True,0.,.995,.99)
                    start=j+1
            stats.update(counts=np.bincount(a,minlength=3).tolist(),credited_ticks=int(sum(spans)))
            np.savez_compressed(d/'rollout.npz',ticks=t,x=x,mask=m,actions=a,oldlog=logp,values=v,labels=y,
                                rewards=rewards,spans=spans,adv=adv,returns=ret,tick_rewards=self.reward)
            if self.train and len(t)>1:
                before=[p.detach().clone() for p in self.net.parameters()]
                coef=.35*.9**self.round if self.arm=='dapg' else 0.
                batch=tensors(x,m)
                hist=[]
                for epoch in range(4):
                    logits,val=self.net(batch)
                    loss,info=ppo_loss(logits,val,batch['mask'],torch.LongTensor(a),torch.FloatTensor(logp),
                        torch.FloatTensor(adv),torch.FloatTensor(ret),torch.LongTensor(y),.2,.35,.01,coef)
                    assert torch.isfinite(loss)
                    if epoch==0:assert abs(info['approx_kl'])<1e-5
                    if info['approx_kl']>.025:break
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(),.5,error_if_nonfinite=True)
                    self.opt.step()
                    hist.append(info)
                diff=sum((p-b).square().sum().item() for p,b in zip(self.net.parameters(),before))**.5
                assert diff>0
                stats.update(gradient_steps=len(hist),bc_coef=coef,metrics=hist,weight_change=diff)
        if self.train:
            torch.save(dict(arm=self.arm,net=self.net.state_dict(),opt=self.opt.state_dict(),
                       excluded_from_submission=True,round=self.round+1),d/'extra_only.pt')
        return stats

