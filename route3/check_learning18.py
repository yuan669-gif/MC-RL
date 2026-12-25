"""Read-only deterministic numerical tests and paired replay, no environment or weight update."""
from pathlib import Path
import sys, ast,json
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'upstream'))
torch.set_num_threads(1)
torch.manual_seed(0)

def functions(path,names):
    tree=ast.parse((HERE/'code/mc_rl'/path).read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    g=dict(torch=torch,F=F,np=np)
    exec(compile(tree,path,'exec'),g)
    return [g[n] for n in names]

def verify():
    gae,loss=functions('ppo.py',['compute_gae','ppo_loss'])
    bc,=functions('imitation.py',['bc_step'])
    a,r=gae([1,2,4],[.5,1,2],[0,1,0],10,.9,1.)
    np.testing.assert_allclose(r,[2.8,2,13])
    np.testing.assert_allclose(a,[2.3,1,11])
    logits=torch.tensor([[0.,0.,100.],[0.,0.,100.]],requires_grad=True)
    mask=torch.tensor([[True,True,False]]*2)
    def run(coef,labels=(1,2)):
        return loss(logits,torch.zeros(2),mask,torch.tensor([0,1]),
            torch.tensor([.25,1.]).log(),torch.tensor([1.,-1.]),torch.zeros(2),torch.tensor(labels),.2,.5,.01,coef)
    base,b=run(0)
    assert abs(b['pg_loss']+.2)<1e-5 and b['clip_frac']==1
    total,s=run(.5)
    assert s['bc_valid']==1 and s['bc_invalid']==1
    assert abs(float((total-base).detach())-.5*np.log(2))<1e-5
    assert torch.allclose(run(.5,(-1,3))[0],base)
    total.backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[:,2].any()
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x=torch.nn.Parameter(torch.zeros(2,3))
        def forward(self,obs):return self.x.masked_fill(~obs,-1e9),None
    model=Probe()
    # Learning rate zero for this synthetic gradient check.
    val=bc(model,torch.optim.SGD(model.parameters(),lr=0),mask,torch.tensor([0,1]),torch.tensor([1.,2.,1.]))
    assert abs(val-np.log(2))<1e-5 and torch.allclose(model.x.grad[1,1],2*model.x.grad[0,0])
    print('PASS terminal/bootstrap GAE, signed PPO clipping, DAPG label masking, BC weighted gradient')

def replay():
    from legacy import load_frozen,WEIGHTS
    from mc_rl.macros import MACROS
    assert [MACROS[k] for k in (14,26,27)]==['sneak','dig_down','seal_above']
    import bc_folds
    from collections import Counter
    d=np.load(bc_folds.DEMO/'demo_0.npz')
    v,y=d['vec'],d['labels']
    split=bc_folds.make_split(0)
    idx=np.flatnonzero((split['task']=='shelter')&(v[:,12]==0))
    x={k:torch.as_tensor(d[k][idx]) for k in ('vec','mask','pov')}
    models={k:load_frozen(f)[0] for k,f in WEIGHTS.items()}
    print('Checkpoints loaded, tasks',len(idx))
    out={}
    with torch.no_grad():
        for mode in ['original','bounded']:
            mask=x['mask'].clone()
            if mode=='bounded':
                # Compare an isolated action mask change, without claiming to
                # simulate the full current controller or placement success.
                mask[(-8*x['vec'][:,9]>=2)&mask[:,27],14]=False
            z={k:f(dict(x,mask=mask))[0] for k,f in models.items()}
            out[mode]={}
            for key,logits in z.items():
                preds=logits.argmax(1).numpy()
                out[mode][key]={}
                for seed in sorted(set(split['seed'][idx])):
                    ids=split['seed'][idx]==seed
                    out[mode][key][str(seed)]={a:dict(Counter(MACROS[p] for p in preds[ids&(y[idx]==MACROS.index(a))])) for a in ['dig_down','seal_above']}
    (HERE/'il_review'/'frozen.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
if __name__=='__main__':
    verify()
    replay()
