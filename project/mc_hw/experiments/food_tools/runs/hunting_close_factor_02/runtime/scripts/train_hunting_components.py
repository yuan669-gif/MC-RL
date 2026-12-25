"""Fixed episode partitions, separate component gates, no external data/weights."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.hunting import HuntNet,ACTIONS
from mc_rl.features import VECTOR_NAMES
from mc_rl.hunt_approach import APPROACH_IDS,simplify_labels

def calibrate(prob,truth):
 truth=np.asarray(truth,dtype=bool);prob=np.asarray(prob);choices=[]
 for threshold in np.linspace(.1,.95,35):
  pred=prob>=threshold;tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
  precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
  if tp>=2 and precision>=.8:choices.append((recall,precision,float(threshold),tp,fp,fn))
 if not choices:return dict(passed=False,threshold=None,tp=0,fp=0,fn=int(truth.sum()),precision=0.,recall=0.)
 recall,precision,threshold,tp,fp,fn=max(choices)
 return dict(passed=recall>=.3,threshold=threshold,tp=tp,fp=fp,fn=fn,precision=precision,recall=recall)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--demos',required=True);ap.add_argument('--out',required=True);ap.add_argument('--mode',choices=['approach','attack','joint'],required=True);ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--components');ap.add_argument('--simplify-actions',action='store_true');ap.add_argument('--init');ap.add_argument('--recovery-weight',type=int,default=1);a=ap.parse_args()
 torch.set_num_threads(2);torch.manual_seed(93);rng=np.random.default_rng(93);root=Path(a.demos);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 def load(part):
  report=json.loads((root/'quality_report.json').read_text());seeds=sorted(r['seed'] for r in report if r['partition']==part and r['accepted'])
  return [dict(np.load(root/part/f'hunt_{seed}.npz')) for seed in seeds]
 train=load('train');validation=load('validation')
 if not train or not validation:raise RuntimeError('Empty fixed partition')
 dim=train[0]['vec'].shape[-1];mask=[0.]*dim
 for i,(name,scale) in enumerate(VECTOR_NAMES):
  if name in ('pitch','stuck','life','air'):mask[i]=1.
 net=HuntNet(dim,vec_mask=mask);gate_net=None;gate_data=None
 if a.init:net.load_state_dict(torch.load(a.init,map_location='cpu')['state_dict'])
 pitch_index=next(i for i,(name,_) in enumerate(VECTOR_NAMES) if name=='pitch')
 if a.simplify_actions:
  for group in (train,validation):
   for e in group:e['labels']=simplify_labels(e['labels'],e['vec'][:,pitch_index])
 if a.mode=='joint':
  comp=Path(a.components);approach=torch.load(comp/'approach/model.pt',map_location='cpu');gate_data=torch.load(comp/'attack/model.pt',map_location='cpu')
  net.load_state_dict(approach['state_dict']);gate_net=HuntNet(**gate_data['config']);gate_net.load_state_dict(gate_data['state_dict']);gate_net.eval()
 opt=torch.optim.Adam(net.parameters(),lr=2e-4 if a.simplify_actions else 1e-4)
 def indices(group):return [(i,j) for i,e in enumerate(group) for j in range(len(e['labels'])) if a.mode!='approach' or e['phase'][j]==1]
 def batches(group,shuffle):
  ids=indices(group)
  if not ids:raise RuntimeError('No component samples')
  if shuffle:
   if a.recovery_weight>1:
    original=list(ids)
    ids += [(i,j) for i,j in original if 'post_attack' in group[i] and group[i]['post_attack'][j]>0]*(a.recovery_weight-1)
   if a.mode=='attack':
    positives=[x for x in ids if group[x[0]]['ready'][x[1]]];negatives=[x for x in ids if not group[x[0]]['ready'][x[1]]]
    if not positives or not negatives:raise RuntimeError('Missing readiness class')
    ids=[(positives if k%2 else negatives)[int(rng.integers(len(positives if k%2 else negatives)))] for k in range(max(len(ids),512))]
   else:
    if a.simplify_actions:
     # Natural-frequency samples; avoid giving three rare camera examples a full class share.
     ids=ids*max(1,int(np.ceil(512/len(ids))))
    else:
     counts=np.bincount([group[i]['labels'][j] for i,j in ids],minlength=len(ACTIONS));weights=np.array([1./max(1,counts[group[i]['labels'][j]]) for i,j in ids]);weights/=weights.sum();ids=[ids[k] for k in rng.choice(len(ids),size=max(512,len(ids)),replace=True,p=weights)]
   rng.shuffle(ids)
  for start in range(0,len(ids),48):
   pv=[];ve=[];la=[];ph=[];rd=[]
   for i,j in ids[start:start+48]:
    e=group[i];ix=np.maximum(np.arange(j-7,j+1),0);pv.append(e['pov'][ix]);ve.append(e['vec'][ix]);la.append(e['labels'][j]);ph.append(e['phase'][j]);rd.append(e['ready'][j])
   yield [torch.as_tensor(np.asarray(x)) for x in (pv,ve,la,ph,rd)]
 def action_logits(logits):
  if a.simplify_actions and a.mode!='attack':
   valid=torch.zeros(len(ACTIONS),dtype=torch.bool,device=logits.device);valid[list(APPROACH_IDS)]=True
   logits=logits.masked_fill(~valid,-1e9)
  return logits
 counts=np.bincount([e['labels'][j] for e in train for j in range(len(e['labels'])) if e['labels'][j] in APPROACH_IDS],minlength=len(ACTIONS))
 action_weights=torch.tensor(np.clip(np.sqrt(max(1,counts.max())/np.maximum(1,counts)),1,2),dtype=torch.float)
 best=None;history=[]
 for epoch in range(a.epochs):
  net.train()
  for pv,ve,la,ph,rd in batches(train,True):
   logits,phase,ready=net(pv,ve.float())
   if a.simplify_actions and a.mode!='attack':
    usable=la!=10
    action_loss=F.cross_entropy(action_logits(logits[usable]),la[usable].long(),weight=action_weights) if usable.any() else logits.sum()*0
    loss=action_loss+.4*F.cross_entropy(phase,ph.long())
   else:loss=F.binary_cross_entropy_with_logits(ready,rd.float()) if a.mode=='attack' else F.cross_entropy(logits,la.long())+.4*F.cross_entropy(phase,ph.long())
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();truth=[];predictions=[];probs=[];labels_ready=[];loss_sum=0.;count=0
  with torch.no_grad():
   for pv,ve,la,ph,rd in batches(validation,False):
    logits,phase,ready=net(pv,ve.float())
    if gate_net is not None:ready=gate_net(pv,ve.float())[2]
    valid_action=(la!=10) if a.simplify_actions and a.mode!='attack' else torch.ones_like(la,dtype=torch.bool)
    truth.extend(la[valid_action].tolist());predictions.extend(action_logits(logits)[valid_action].argmax(-1).tolist());probs.extend(ready.sigmoid().tolist());labels_ready.extend(rd.tolist());count+=len(la)
    loss_sum+=float(F.binary_cross_entropy_with_logits(ready,rd.float(),reduction='sum')) if a.mode=='attack' else float(F.cross_entropy(action_logits(logits[valid_action]),la[valid_action].long(),reduction='sum')) if valid_action.any() else 0.
  truth=np.array(truth);predictions=np.array(predictions);classes=np.unique(truth);balanced=float(np.mean([np.mean(predictions[truth==c]==c) for c in classes]));move=np.isin(truth,[0,1]);move_recall=float(np.mean(np.isin(predictions[move],[0,1]))) if move.any() else 0.
  gate=calibrate(probs,labels_ready);passed=gate['passed'] if a.mode=='attack' else (gate['passed'] and balanced>=.3 and move_recall>=.4) if a.mode=='joint' else balanced>=.35 and move_recall>=.4
  row=dict(epoch=epoch+1,mode=a.mode,passed=bool(passed),balanced_action_accuracy=balanced,movement_recall=move_recall,validation_loss=loss_sum/count,attack=gate);history.append(row);print('COMPONENT',row,flush=True)
  rank=(int(passed),gate['recall'] if a.mode=='attack' else balanced,-loss_sum/count)
  if best is None or rank>best:
   best=rank;payload=dict(config=net.config(),state_dict=net.state_dict(),validation=row,attack_threshold=gate['threshold'],fixed_split=json.loads((root/'split.json').read_text()),simplified_approach=a.simplify_actions)
   if gate_net is not None:
    payload.update(ready_config=gate_data['config'],ready_state_dict=gate_data['state_dict'],attack_threshold=gate_data['attack_threshold'])
   torch.save(payload,out/'candidate.pt');(out/'result.json').write_text(json.dumps(row,indent=2))
   if passed:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 result=json.loads((out/'result.json').read_text());(out/'gate.txt').write_text('PASS' if result['passed'] else 'FAIL')
if __name__=='__main__':main()
