"""Short BC-only candidate. Historical heldout is development data, not final test.
No game environment, survival update, or automatic submission promotion.
"""
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
EXP=ROOT/'experiments/wood_feedback_20261210'
sys.path.insert(0,'/home/nxz/mc_upstream')
sys.path.insert(0,str(EXP/'code'))
from final_bc_wood.models import ActorCritic,to_tensors
from final_bc_wood.macros import MACROS

def save_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--data-dir',type=Path,default=ROOT/'diagnostics/wood_input_audit_20261210')
    p.add_argument('--out',type=Path,default=EXP/'training');a=p.parse_args()
    out=a.out;out.mkdir(exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(610);rng=np.random.default_rng(610)
    audit=a.data_dir
    def load(name):
        with np.load(audit/(name+'_diagnostic_data.npz')) as d:
            return {k:d[k].copy() for k in ('vec','pov','mask','labels')}
    train=load('train');val=load('heldout')
    report=json.loads((audit/'audit.json').read_text())
    checkpoint=Path('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt')
    base=torch.load(checkpoint,map_location='cpu')
    model=ActorCritic(**base['wood_config']);model.load_state_dict(base['wood_state_dict'])
    assert model.vec_dim==61 and train['vec'].shape[1]==61
    labels=train['labels'];classes=np.unique(val['labels'])
    counts=np.bincount(labels,minlength=len(MACROS))
    episode_sizes=np.concatenate([np.full(e['samples'],e['samples']) for e in report['train']['episodes']])
    assert len(episode_sizes)==len(labels)
    # Moderate class AND episode balancing avoids dominance by forward and long failed episodes.
    weights=1/np.sqrt(counts[labels].astype(float)*episode_sizes)
    weights=np.minimum(weights,10*np.median(weights));weights/=weights.sum()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
    def evaluate():
        model.eval();pred=[];expected=[]
        with torch.no_grad():
            for start in range(0,len(val['labels']),128):
                b={k:v[start:start+128] for k,v in val.items() if k!='labels'}
                logits,_=model(to_tensors(b,'cpu'));prob=logits.softmax(-1)
                y=torch.as_tensor(val['labels'][start:start+128])
                pred.extend(prob.argmax(-1).tolist());expected.extend(prob[torch.arange(len(y)),y].tolist())
        y=val['labels'];pred=np.array(pred)
        recall={MACROS[int(c)]:float((pred[y==c]==c).mean()) for c in classes}
        chop=MACROS.index('chop');precision=float((y[pred==chop]==chop).mean()) if (pred==chop).any() else 0.
        return dict(accuracy=float((pred==y).mean()),macro_recall=float(np.mean(list(recall.values()))),
                    per_class_recall=recall,chop_precision=precision,expected_sample_accuracy=float(np.mean(expected)))
    baseline=evaluate();best=baseline['macro_recall'];best_epoch=0;history=[];stale=0;started=time.time()
    config=dict(epochs=a.epochs,lr=3e-5,batch_size=64,seed=610,train_samples=len(labels),development_samples=len(val['labels']),
                selection='macro recall; chop precision and recall must each be >= baseline minus 0.05',
                sampler='sqrt inverse class count * inverse episode size; capped at 10x median weight',
                frozen_survival=True,training='BC only',reserved_game_seeds=[32149,32211],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),baseline=baseline)
    save_json(out/'config.json',config)
    torch.save(base,out/'best.pt')
    for epoch in range(1,a.epochs+1):
        model.train();total=0.
        indices=rng.choice(len(labels),len(labels),replace=True,p=weights)
        for start in range(0,len(indices),64):
            ids=indices[start:start+64];b={k:v[ids] for k,v in train.items() if k!='labels'}
            logits,_=model(to_tensors(b,'cpu'));loss=F.cross_entropy(logits,torch.as_tensor(labels[ids]))
            if not torch.isfinite(loss):raise RuntimeError('nonfinite BC loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(ids)
        metrics=evaluate()
        safe=(metrics['chop_precision']>=baseline['chop_precision']-.05 and
              metrics['per_class_recall']['chop']>=baseline['per_class_recall']['chop']-.05)
        selected=safe and metrics['macro_recall']>best+1e-4
        if selected:
            best=metrics['macro_recall'];best_epoch=epoch;stale=0
            candidate=copy.deepcopy(base);candidate['wood_state_dict']=copy.deepcopy(model.state_dict())
            assert all(torch.equal(candidate['survival_state_dict'][k],v) for k,v in base['survival_state_dict'].items())
            candidate.setdefault('metadata',{})['wood_balanced_20261210']={'epoch':epoch,'metrics':metrics,'config':config}
            torch.save(candidate,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        else:stale+=1
        row=dict(epoch=epoch,loss=total/len(labels),selected=selected,elapsed=time.time()-started,**metrics)
        history.append(row);save_json(out/'history.json',history)
        print('WOOD_BC_EPOCH',json.dumps(row),flush=True)
        if stale>=10:break
    save_json(out/'complete.json',dict(best_epoch=best_epoch,best_macro_recall=best,epochs=len(history),
                                     accepted_offline=best_epoch>0,game_success_tested=False,training_complete=True))
    print('WOOD_BC_COMPLETE',best_epoch,best,flush=True)

if __name__=='__main__':main()
