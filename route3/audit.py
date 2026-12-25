"""Read retained training evidence; no rollouts or checkpoint updates."""
import ast, json, hashlib, sys
from pathlib import Path
from collections import Counter
from build_overlay import HERE,ROOT,FILES
import torch
import numpy as np
sys.path.insert(0,str(ROOT/'upstream'))
import mc_rl
mc_rl.__path__.insert(0,str(HERE/'code/mc_rl'))
from mc_rl import agents,expert,ppo,imitation
from mc_rl.macros import MACROS
from mc_rl.features import VECTOR_INVENTORY_ITEMS,VECTOR_HAND_ITEMS,VECTOR_NAMES
from legacy import load_frozen as load_checkpoint
from mc_rl.tasks import TASK_NAMES
from survive_day.constants import EVAL_SEEDS

old=ROOT/'project/mc_hw'
archive=ROOT/'project/AI_homework/524030910030/524030910030'
run=old/'runs/full_run'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def literal(path,name):
    for x in ast.parse(path.read_text().replace('float(MAX_EPISODE_STEPS)','24000.0')).body:
        if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==name:
            return ast.literal_eval(x.value)
    raise KeyError(name)

def audit():
    torch.set_num_threads(2)
    for mod in (agents,expert,ppo,imitation):
        assert Path(mod.__file__).parent==HERE/'code/mc_rl'
    spec=old/'mc_rl'
    assert literal(spec/'features.py','VECTOR_NAMES')==VECTOR_NAMES
    assert literal(old/'survive_day/constants.py','INVENTORY_ITEMS')==VECTOR_INVENTORY_ITEMS
    assert literal(spec/'features.py','HAND_ITEMS')==VECTOR_HAND_ITEMS
    assert [x[0] for x in literal(spec/'macros.py','MACRO_TABLE')]==list(MACROS)
    tree=ast.parse((spec/'tasks.py').read_text())
    core=next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='TASKS')
    assert [x.args[0].value for x in core.elts]==list(TASK_NAMES)[:len(core.elts)]
    p=run/'ppo'
    cfg=obj(p/'config.json')
    ep=rows(p/'episodes.jsonl')
    updates=rows(p/'metrics.jsonl')
    assert all(x['seed'] not in EVAL_SEEDS for x in ep)
    assert '从 /home/nxz/mc_hw/runs/full_run/bc/bc.pt 初始化' in (p/'console.log').read_text()
    actor,extra=load_checkpoint(p/'last.pt')
    bc,_=load_checkpoint(run/'bc/bc.pt')
    selected=torch.load(archive/'weights/best.pt',map_location='cpu',weights_only=True)
    k=extra['update']
    at=updates[k-1]
    assert at['ticks']==extra['ticks'] and at['update']==k and at['bc_loss']>0
    assert actor.config()==bc.config()
    saved=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
    matches=sum(torch.equal(v,selected['survival_state_dict'][n]) for n,v in saved['state_dict'].items())
    import runpy
    original=runpy.run_path(str(spec/'models.py'))['ActorCritic'](**saved['config'])
    original.load_state_dict(saved['state_dict'])
    torch.manual_seed(921)
    frames=torch.randint(256,(12,64,64,3),dtype=torch.uint8)
    vectors=torch.randn(12,67)
    a=original(dict(pov=frames,vec=vectors[:,:61]))
    b=actor(dict(pov=frames,vec=vectors))
    assert all(torch.allclose(x,y,atol=1e-6) for x,y in zip(a,b))
    # Numerical DAPG check: the increase must equal the CE on labeled rows.
    logits=torch.tensor([[0.,2.,5.],[0.,1.,0.]],requires_grad=True)
    args=(logits,torch.zeros(2),torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool),
          torch.tensor([0,1]),torch.zeros(2),torch.tensor([2.,1.]),torch.ones(2),torch.tensor([0,-1]),.2,.5,.01)
    base,_=ppo.ppo_loss(*args,0.)
    mixed,stat=ppo.ppo_loss(*args,.5)
    delta=mixed-base
    assert torch.allclose(delta,.5*torch.logsumexp(logits[0,:2],dim=0))
    grad=torch.autograd.grad(delta,logits)[0]
    assert grad[0,0]<0 and grad[0,2]==0 and grad[1].abs().sum()==0
    # Exercise bc_step on a disposable linear layer with no policy data.
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w=torch.nn.Parameter(torch.zeros(2,2))
        def forward(self,x):return x@self.w,None
    m=Tiny()
    loss=imitation.bc_step(m,torch.optim.SGD(m.parameters(),lr=.1),torch.eye(2),
                            torch.tensor([0,1]),torch.tensor([1.,2.]))
    assert isinstance(loss,float) and m.w[1,1]>m.w[0,0]>0
    day=agents.DaytimeScript()
    for sun,logs,planks,stick,table,name in [(0,0,0,0,0,'sneak'),(1,1,0,0,0,'craft_planks'),
        (1,0,6,0,0,'craft_stick'),(1,0,4,4,0,'craft_table'),(1,0,0,4,1,'sneak')]:
        assert day.choose({},dict(sun=sun,log=logs,planks=planks,stick=stick,crafting_table=table))==name
    base_results={}
    for key in ('noop','daytime','random_macro','policy','ablation'):
        r=obj(archive/'results'/(key+'.json'))
        if isinstance(r,dict):
            base_results[key]={k:r.get(k) for k in ('median_survival_steps','survived_day_count','seeds')}
    summary=dict(answers=FILES,source_sha={k:sha(HERE/'code/mc_rl'/(k+'.py')) for k in FILES},
        release='3add573f62ec1aad576012ef38c02cc73bac0edb',bc_sha=sha(run/'bc/bc.pt'),
        checkpoint_sha=sha(p/'last.pt'),training=cfg,checkpoint={key:at[key] for key in
        ('update','episodes','ticks','bc_coef','bc_loss','bc_acc')},model=actor.config(),
        saved_decisions_from_full_rollouts=k*cfg['num_envs']*cfg['rollout_steps'],
        last_metrics={key:updates[-1][key] for key in ('update','episodes','ticks')},
        episode_lines=len(ep),completed_decisions=sum(r['decisions'] for r in ep),
        first_100_decisions=sum(r['decisions'] for r in ep[:100]),last_episode_ticks=ep[-1]['ticks'],
        tasks=dict(Counter(x['task'] for x in ep)),successes=dict(Counter(x['task'] for x in ep if x['success'])),
        archive_metadata=obj(archive/'results/training/training.json'),archive_weight=sha(archive/'weights/best.pt'),
        tensor_matches=matches,tensor_count=len(actor.state_dict()),historical_only=base_results,
        budget_exceeded=len(ep)>100,additional_online_steps=0)
    (HERE/'evidence.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print('AUDIT_OK',summary['checkpoint'],summary['tasks'],matches)
if __name__=='__main__':audit()
