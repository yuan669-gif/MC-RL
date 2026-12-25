import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.hunting import HuntNet

def main():
 p=argparse.ArgumentParser();p.add_argument('--demos',required=True);p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=30);a=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(91);rng=np.random.default_rng(91)
 files=sorted(Path(a.demos).glob('hunt_*.npz'))
 if len(files)<4:raise RuntimeError('Need at least four populated episodes for whole-episode validation')
 episodes=[dict(np.load(f)) for f in files];val_ids=set(range(3,len(files),4))
 train=[e for i,e in enumerate(episodes) if i not in val_ids];val=[e for i,e in enumerate(episodes) if i in val_ids]
 if sum(e['ready'].sum() for e in train)<10:raise RuntimeError('Insufficient confirmed attack positives; collect more before training')
 net=HuntNet(train[0]['vec'].shape[-1]);opt=torch.optim.Adam(net.parameters(),lr=2e-4)
 def batches(group,shuffle):
  indices=[(i,j) for i,e in enumerate(group) for j in range(len(e['labels']))]
  if shuffle:rng.shuffle(indices)
  for start in range(0,len(indices),64):
   rows=indices[start:start+64];pv=[];ve=[];la=[];ph=[];rd=[]
   for i,j in rows:
    e=group[i];idx=np.maximum(np.arange(j-7,j+1),0);pv.append(e['pov'][idx]);ve.append(e['vec'][idx]);la.append(e['labels'][j]);ph.append(e['phase'][j]);rd.append(e['ready'][j])
   yield [torch.as_tensor(np.asarray(x)) for x in (pv,ve,la,ph,rd)]
 counts=np.bincount(np.concatenate([e['labels'] for e in train]),minlength=11);weights=torch.tensor(np.maximum(counts,1)**-.5,dtype=torch.float);weights/=weights.mean()
 positives=sum(e['ready'].sum() for e in train);total=sum(len(e['ready']) for e in train)
 history=[];best=float('inf');out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for epoch in range(a.epochs):
  net.train()
  for pv,ve,la,ph,rd in batches(train,True):
   logits,phase,ready=net(pv,ve.float());loss=F.cross_entropy(logits,la.long(),weight=weights)+.4*F.cross_entropy(phase,ph.long())+.5*F.binary_cross_entropy_with_logits(ready,rd.float(),pos_weight=torch.tensor(min(10.,(total-positives)/positives)))
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();n=correct=tp=fp=fn=0;vl=0.
  with torch.no_grad():
   for pv,ve,la,ph,rd in batches(val,False):
    logits,phase,ready=net(pv,ve.float());n+=len(la);correct+=int((logits.argmax(-1)==la).sum());vl+=float(F.cross_entropy(logits,la.long(),reduction='sum'))
    pred=(ready.sigmoid()>=.7)&(phase.argmax(-1)==2);truth=rd.bool();tp+=int((pred&truth).sum());fp+=int((pred&~truth).sum());fn+=int((~pred&truth).sum())
  row=dict(epoch=epoch+1,val_loss=vl/n,action_accuracy=correct/n,attack_tp=tp,attack_fp=fp,attack_fn=fn);history.append(row);print('TRAIN',row,flush=True)
  if vl/n<best:
   best=vl/n;torch.save(dict(config=net.config(),state_dict=net.state_dict(),attack_threshold=.7,validation=row,split=dict(train=[f.name for i,f in enumerate(files) if i not in val_ids],validation=[f.name for i,f in enumerate(files) if i in val_ids])),out/'hunt.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
if __name__=='__main__':main()
