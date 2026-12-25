"""Controlled offline history ablation. Frozen BC features + identical GRU heads.
Current-only control repeats the current embedding four times. History arm uses
four causal saved observations; labels/teacher actions never enter the inputs.
Candidates are diagnostic adapters, not submission-ready checkpoints.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
EXP=ROOT/'experiments/wood_history_20261210'
sys.path.insert(0,'/home/nxz/mc_upstream')
sys.path.insert(0,str(ROOT/'experiments/wood_feedback_20261210/code'))
from final_bc_wood.models import to_tensors
from final_bc_wood.skill_chain import load_skill_agent
from final_bc_wood.macros import MACROS
from final_bc_wood.features import vector_size,task_of_vectors,core_vector_size
from final_bc_wood.tasks import TASK_INDEX,TASKS
ALLOWED={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','chop','attack'}
CHECKPOINT=Path('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt')

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def windows(ticks,length=4):
    """Left pad within a continuous causal segment, never cross a file or gap."""
    ids=[];start=0
    for i,t in enumerate(ticks):
        if i and (t<=ticks[i-1] or t-ticks[i-1]>192):start=i
        begin=max(start,i-length+1)
        while begin<i and t-ticks[begin]>384:begin+=1
        row=list(range(begin,i+1));ids.append([begin]*(length-len(row))+row)
    return np.asarray(ids,dtype=np.int64)

class ResidualHead(nn.Module):
    def __init__(self,actions):
        super().__init__();self.norm=nn.LayerNorm(256);self.gru=nn.GRU(256,128,batch_first=True)
        self.output=nn.Linear(128,actions);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,base,mask):
        h,_=self.gru(self.norm(x));logits=base+self.output(h[:,-1])
        return logits.masked_fill(~mask,-1e8)

def prepare():
    EXP.mkdir(parents=True,exist_ok=False)
    meta=json.loads((ROOT/'project/AI_homework/524030910030/524030910030/results/final_bc_wood/training.json').read_text())
    corr=ROOT/'experiments/wood_feedback_20261210/corrections'
    paths={'train':meta['train_episodes']+[str(corr/('wood_%d.npz'%s)) for s in range(33001,33005)],
           'development':meta['heldout_episodes']+[str(corr/('wood_%d.npz'%s)) for s in (33005,33006)]}
    assert not set(paths['train'])&set(paths['development'])
    model=load_skill_agent(CHECKPOINT).wood_model.eval();manifest={'splits':{},'checkpoint_sha256':hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        'schema':61,'history_length':4,'max_neighbor_gap_ticks':192,'max_history_span_ticks':384,
        'limitations':'Historical data has missing expert provenance; this tests memory with frozen visual representations, not all temporal architectures. Saved observations are irregularly spaced.',
        'selection':'Development macro recall with chop precision/recall floors; no final holdout used.',
        'arms':['current_repeat','history4'],'seeds':[711,712,713],'max_epochs':30,'early_stop_patience':8,
        'new_game_training':False,'submission_promotion':False}
    hashes={}
    for split,files in paths.items():
        parts=[];episodes=[]
        for file in files:
            digest=hashlib.sha256(Path(file).read_bytes()).hexdigest()
            assert digest not in hashes or hashes[digest]==split,'cross-split duplicate file'
            hashes[digest]=split
            with np.load(file) as f:d={k:f[k].copy() for k in ('vec','pov','mask','labels')}
            tasks=task_of_vectors(d['vec']);ticks=np.rint(d['vec'][:,11]*24000).astype(int)
            keep=np.isin(tasks,[TASK_INDEX[n] for n in ('wood','craft','tools')])&np.array([MACROS[int(y)] in ALLOWED for y in d['labels']])
            d['vec']=np.pad(d['vec'],((0,0),(0,61-d['vec'].shape[1])))
            start=core_vector_size()-len(TASKS);d['vec'][:,start:start+len(TASKS)]=0;d['vec'][:,start+TASK_INDEX['wood']]=1
            d['mask']=np.pad(d['mask'],((0,0),(0,len(MACROS)-d['mask'].shape[1])))
            mask=d['mask']&np.array([n in ALLOWED for n in MACROS])
            features=[];base=[]
            with torch.no_grad():
                for i in range(0,len(ticks),128):
                    b=to_tensors({k:d[k][i:i+128] for k in ('vec','pov','mask')},'cpu')
                    h=model.features(b);logits,_=model(b);features.append(h.numpy());base.append(logits.numpy())
            h=np.concatenate(features);logits=np.concatenate(base);ids=windows(ticks)
            assert np.all(ids<=np.arange(len(ticks))[:,None])
            y=d['labels'][keep];assert mask[keep][np.arange(len(y)),y].all()
            part=dict(x=h[ids[keep]],base=logits[keep],mask=mask[keep],labels=y)
            parts.append(part);episodes.append(dict(path=file,sha256=digest,raw_rows=len(ticks),samples=len(y),
                full_history_rows=int((ids[keep][:,0]!=ids[keep][:,-1]).sum())))
        merged={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(EXP/(split+'.npz'),**merged)
        manifest['splits'][split]=dict(samples=len(merged['labels']),episodes=episodes)
        print('HISTORY_DATA_READY',split,len(merged['labels']),flush=True)
    write(EXP/'manifest.json',manifest)

def evaluate(model,data,arm):
    model.eval();pred=[];probs=[]
    with torch.no_grad():
        for i in range(0,len(data['labels']),256):
            x=data['x'][i:i+256]
            if arm=='current_repeat':x=x[:,-1:].repeat(1,4,1)
            p=model(x,data['base'][i:i+256],data['mask'][i:i+256]).softmax(-1)
            pred.append(p.argmax(-1));probs.append(p)
    pred=torch.cat(pred);p=torch.cat(probs);y=data['labels'];classes=y.unique()
    recall={MACROS[int(c)]:float((pred[y==c]==c).float().mean()) for c in classes}
    chop=MACROS.index('chop');precision=float((y[pred==chop]==chop).float().mean()) if (pred==chop).any() else 0.
    return dict(accuracy=float((pred==y).float().mean()),macro_recall=float(np.mean(list(recall.values()))),
                per_class_recall=recall,chop_precision=precision,nll=float(-p[torch.arange(len(y)),y].clamp_min(1e-8).log().mean()))

def train():
    out=EXP/'training';out.mkdir(exist_ok=False);started=time.time();summary=[]
    def load(split):
        with np.load(EXP/(split+'.npz')) as f:return {k:torch.from_numpy(f[k].copy()) for k in f.files}
    tr,dev=load('train'),load('development');counts=torch.bincount(tr['labels'],minlength=len(MACROS)).float()
    weights=(counts.sum()/counts.clamp_min(1)).pow(.35);weights=weights/weights.mean()
    for seed in (711,712,713):
        for arm in ('current_repeat','history4'):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=ResidualHead(len(MACROS));optimizer=torch.optim.Adam(model.parameters(),lr=2e-4)
            baseline=evaluate(model,dev,arm);best=baseline['macro_recall'];stale=0;best_epoch=0;history=[]
            run=out/('%s_%s'%(arm,seed));run.mkdir()
            write(run/'baseline.json',baseline)
            for epoch in range(1,31):
                model.train();order=rng.permutation(len(tr['labels']));loss_sum=0.
                for i in range(0,len(order),128):
                    ids=order[i:i+128];x=tr['x'][ids]
                    if arm=='current_repeat':x=x[:,-1:].repeat(1,4,1)
                    logits=model(x,tr['base'][ids],tr['mask'][ids]);loss=F.cross_entropy(logits,tr['labels'][ids],weight=weights)
                    assert torch.isfinite(loss)
                    optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();loss_sum+=float(loss)*len(ids)
                metric=evaluate(model,dev,arm)
                eligible=metric['chop_precision']>=baseline['chop_precision']-.05 and metric['per_class_recall']['chop']>=baseline['per_class_recall']['chop']-.05
                selected=eligible and metric['macro_recall']>best+1e-4
                if selected:
                    best=metric['macro_recall'];best_epoch=epoch;stale=0
                    torch.save(dict(state_dict=model.state_dict(),arm=arm,seed=seed,epoch=epoch,metrics=metric,
                        encoder_checkpoint_sha256=json.loads((EXP/'manifest.json').read_text())['checkpoint_sha256']),run/'best.tmp')
                    (run/'best.tmp').replace(run/'best.pt')
                else:stale+=1
                history.append(dict(epoch=epoch,loss=loss_sum/len(order),selected=selected,**metric));write(run/'history.json',history)
                print('HISTORY_EPOCH',arm,seed,json.dumps(history[-1]),flush=True)
                if stale>=8:break
            row=dict(arm=arm,seed=seed,best_epoch=best_epoch,best_macro_recall=best,baseline=baseline['macro_recall'],epochs=len(history),game_tested=False)
            summary.append(row);write(run/'complete.json',row);write(out/'results.json',summary)
    write(out/'complete.json',dict(runs=summary,elapsed=time.time()-started,submission_promoted=False))
    print('HISTORY_ABLATION_COMPLETE',flush=True)

def smoke():
    assert windows([0,8,16,24,400,408]).tolist()==[[0]*4,[0,0,0,1],[0,0,1,2],[0,1,2,3],[4]*4,[4,4,4,5]]
    assert windows([0,48,8,16]).tolist()[-1]==[2,2,2,3]
    ticks=np.arange(10)*8
    assert np.array_equal(windows(ticks)[:5],windows(ticks[:5])),'future leakage'
    torch.manual_seed(4);model=ResidualHead(len(MACROS));x=torch.randn(2,4,256);base=torch.randn(2,len(MACROS));mask=torch.ones_like(base,dtype=torch.bool);mask[:,0]=False
    torch.testing.assert_close(model(x,base,mask)[:,1:],base[:,1:]);assert (model(x,base,mask)[:,0]<-1e7).all()
    model(x,base,mask)[:,1:].sum().backward();assert model.output.weight.grad is not None
    print('HISTORY_SMOKE_OK causal windows; boundary/gap reset; no future labels; baseline logits preserved; gradients valid',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','smoke']);a=p.parse_args()
    {'prepare':prepare,'train':train,'smoke':smoke}[a.command]()
