from run_open_scan import HERE
from pathlib import Path
import tempfile
from open_scan import controller
controller()
from extra_policy20 import Trial,np,torch
from student_opening import selector
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    for arm in ['ppo','dapg','bc']:
        learner=Trial(arm,78601,arm!='bc')
        f=selector(learner.actions,learner,arm=='dapg')
        f.goal=4
        for t in range(101):
            s=dict(x=t/20,z=0.,log=int(t>=50),dist=t/20,pitch=0.,life=20,air=300)
            learner.observe(t,s)
            if 50<=t<57 or t==100:continue
            f.step(t,s,None)
        r=learner.finish(p,dict(ticks=100))
        assert r['credited_ticks']==93
        assert bool(r['gradient_steps'])==(arm!='bc')
        if arm!='bc':
            model=Trial(arm,78602,False,p/'extra_only.pt')
            assert model.round==1
        print(arm,r['decision_steps'],r['gradient_steps'],r.get('bc_coef'),r.get('weight_change'))

