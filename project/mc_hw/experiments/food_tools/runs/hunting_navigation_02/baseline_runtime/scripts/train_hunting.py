import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.hunting import HuntNet

def main():
 p=argparse.ArgumentParser();p.add_argument('--demos',required=True);p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=40);a=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(91);rng=np.random.default_rng(91)
 files=sorted(Path(a.demos).glob('hunt_*.npz'))
 if len(files)<4:raise RuntimeError('Need at least four populated episodes for whole-episode validation')
 episodes=[dict(np.load(f)) for f in files]
 # Stratify by scene type, holding out whole episodes, never adjacent frames.
 groups={}
 for i,e in enumerate(episodes):
  kind=int(np.bincount(e['phase'],minlength=4).argmax());groups.setdefault(kind,[]).append(i)
 val_ids=set()
 for ids in groups.values():
  shuffled=rng.permutation(ids);val_ids.update(map(int,shuffled[:max(1,len(ids)//4)]))
 train=[e for i,e in enumerate(episodes) if i not in val_ids];val=[e for i,e in enumerate(episodes) if i in val_ids]
 if not train or not val:raise RuntimeError('Empty episode split')
 if sum(e['ready'].sum() for e in val)<4:raise RuntimeError('Insufficient validation attack positives')
 if set(np.concatenate([e['phase'] for e in train]).tolist())!={0,1,2,3}:raise RuntimeError('Missing phase coverage')
 if sum(e['ready'].sum() for e in train)<10:raise RuntimeError('Insufficient confirmed attack positives; collect more before training')
 net=HuntNet(train[0]['vec'].shape[-1]);opt=torch.optim.Adam(net.parameters(),lr=2e-4)
 def batches(group,shuffle):
  indices=[(i,j) for i,e in enumerate(group) for j in range(len(e['labels']))]
  if shuffle:
   sampling=np.asarray([12. if group[i]['ready'][j] else 2. if group[i]['phase'][j] in (0,3) else 1. for i,j in indices]);sampling/=sampling.sum()
   indices=[indices[k] for k in rng.choice(len(indices),size=len(indices),replace=True,p=sampling)]
  for start in range(0,len(indices),64):
   rows=indices[start:start+64];pv=[];ve=[];la=[];ph=[];rd=[]
   for i,j in rows:
    e=group[i];idx=np.maximum(np.arange(j-7,j+1),0);pv.append(e['pov'][idx]);ve.append(e['vec'][idx]);la.append(e['labels'][j]);ph.append(e['phase'][j]);rd.append(e['ready'][j])
   yield [torch.as_tensor(np.asarray(x)) for x in (pv,ve,la,ph,rd)]
 counts=np.bincount(np.concatenate([e['labels'] for e in train]),minlength=11);weights=torch.tensor(np.maximum(counts,1)**-.5,dtype=torch.float);weights/=weights.mean()
 positives=sum(e['ready'].sum() for e in train);total=sum(len(e['ready']) for e in train)
 history=[];best=None;out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for epoch in range(a.epochs):
  net.train()
  for pv,ve,la,ph,rd in batches(train,True):
   logits,phase,ready=net(pv,ve.float());loss=F.cross_entropy(logits,la.long(),weight=weights)+.4*F.cross_entropy(phase,ph.long())+F.binary_cross_entropy_with_logits(ready,rd.float())
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();n=correct=0;vl=pl=rl=0.;probs=[];truths=[]
  with torch.no_grad():
   for pv,ve,la,ph,rd in batches(val,False):
    logits,phase,ready=net(pv,ve.float());n+=len(la);correct+=int((logits.argmax(-1)==la).sum());vl+=float(F.cross_entropy(logits,la.long(),reduction='sum'))
    pl+=float(F.cross_entropy(phase,ph.long(),reduction='sum'));rl+=float(F.binary_cross_entropy_with_logits(ready,rd.float(),reduction='sum'))
    probs.extend(ready.sigmoid().tolist());truths.extend(rd.bool().tolist())
  probs=np.asarray(probs);truth=np.asarray(truths);choices=[]
  for threshold in np.linspace(.2,.95,31):
   pred=probs>=threshold;tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
   if tp>=2 and precision>=.8:choices.append((recall,precision,float(threshold),tp,fp,fn))
  if choices:recall,precision,threshold,tp,fp,fn=max(choices)
  else:recall=precision=0.;threshold=1.1;tp=fp=0;fn=int(truth.sum())
  score=(vl+.4*pl+rl)/n
  row=dict(epoch=epoch+1,val_loss=vl/n,multitask_val_loss=score,action_accuracy=correct/n,attack_tp=tp,attack_fp=fp,attack_fn=fn,attack_precision=precision,attack_recall=recall,attack_threshold=threshold,gate_calibrated=bool(choices));history.append(row);print('TRAIN',row,flush=True)
  rank=(int(bool(choices)),recall,-score)
  if best is None or rank>best:
   best=rank;torch.save(dict(config=net.config(),state_dict=net.state_dict(),attack_threshold=threshold,validation=row,split=dict(train=[f.name for i,f in enumerate(files) if i not in val_ids],validation=[f.name for i,f in enumerate(files) if i in val_ids])),out/'hunt.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
if __name__=='__main__':main()
