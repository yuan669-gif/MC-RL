import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_reference import ReferenceHuntNet,GOAL_ACTIONS,relative_pose

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--baseline',required=True);ap.add_argument('--out',required=True);ap.add_argument('--epochs',type=int,default=40);a=ap.parse_args()
 torch.set_num_threads(2);torch.manual_seed(209);rng=np.random.default_rng(209);baseline=torch.load(a.baseline,map_location='cpu');net=ReferenceHuntNet(baseline['config']);net.initialize(baseline);opt=torch.optim.Adam(net.parameters(),lr=5e-5)
 def load(path):return [dict(np.load(f)) for f in sorted(Path(path).glob('reference_*.npz'))]
 train=load(a.train);val=load(a.validation)
 if len(train)<6 or len(val)<3:raise RuntimeError('Insufficient whole-episode reference coverage')
 def make_batch(group,ids,alternate=None):
  pv=[];ve=[];go=[];ma=[];po=[];pr=[];la=[];vi=[];ce=[];bc=[]
  for i,j in ids:
   e=group[i];ix=np.maximum(np.arange(j-7,j+1),0);use_alt=bool(e['has_alt']) and (rng.random()<.25 if alternate is None else alternate)
   prefix='alt_' if use_alt else '';goal=e['alt_goal'] if use_alt else e['goal'];mask=e['alt_mask'] if use_alt else e['goal_mask'];anchor=e['alt_pose'] if use_alt else e['goal_pose'];tick=int(e['alt_tick'] if use_alt else e['goal_tick'])
   poses=np.stack([relative_pose(dict(yaw=float(e['pose'][k,0]),pitch=float(e['pose'][k,1])),dict(yaw=float(anchor[0]),pitch=float(anchor[1])),int(e['ticks'][k]),tick) for k in ix])
   pv.append(e['pov'][ix]);ve.append(e['vec'][ix]);go.append(goal);ma.append(mask);po.append(poses);pr.append(e['previous'][ix]);la.append(e['labels'][j]);vi.append(e[prefix+'visible'][j]);ce.append(e[prefix+'center'][j]);bc.append(not use_alt)
  return [torch.as_tensor(np.asarray(x)) for x in (pv,ve,go,ma,po,pr,la,vi,ce,bc)]
 def forward(batch):return net(batch[0],batch[1].float(),batch[2],batch[3].float(),batch[4].float(),batch[5])
 # Validation has deterministic original and swapped references, never random alternates.
 def validation_batch(ids,alternate=False):
  return make_batch(val,ids,alternate)

 train_ids=[(i,j) for i,e in enumerate(train) for j in range(len(e['labels']))];val_ids=[(i,j) for i,e in enumerate(val) for j in range(len(e['labels']))]
 difficult=sum(int(np.sum((e['visible']==0)&(e['alt_visible']==1))) for e in val)
 swap_ids=[(i,j) for i,e in enumerate(val) if e['has_alt'] for j in range(len(e['labels'])) if e['visible'][j]==1 and e['alt_visible'][j]==1 and np.linalg.norm(e['center'][j]-e['alt_center'][j])>.16]
 if difficult<8 or len(swap_ids)<10:raise RuntimeError('Validation lacks distractor-only / reference-swap coverage')
 coords=torch.tensor([[(x+.5)/8,(y+.5)/8] for y in range(8) for x in range(8)])
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);history=[];best=None
 for epoch in range(a.epochs):
  net.train();ids=list(train_ids);rng.shuffle(ids)
  for start in range(0,len(ids),32):
   batch=make_batch(train,ids[start:start+32]);action,visible,heat=forward(batch);la,vi,center,bc=batch[6:];known=vi>=0;positive=vi==1
   loss=F.cross_entropy(action[bc],la[bc].long()) if bc.any() else action.sum()*0
   if known.any():loss+=.6*F.binary_cross_entropy_with_logits(visible[known],vi[known].float())
   if positive.any():
    target=(-((coords[None]-center[positive,None].float())**2).sum(-1)/(2*.08**2)).softmax(-1);loss+=.4*(-(target*heat[positive].log_softmax(-1)).sum(-1)).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();labels=[];pred=[];truth=[];scores=[];position=[];distractor_correct=0;distractor_count=0
  with torch.no_grad():
   for start in range(0,len(val_ids),64):
    ids=val_ids[start:start+64];batch=validation_batch(ids);action,visible,heat=forward(batch);labels.extend(batch[6].tolist());pred.extend(action.argmax(-1).tolist());truth.extend(batch[7].tolist());scores.extend(visible.sigmoid().tolist())
    centers=heat.softmax(-1)@coords;positive=batch[7]==1
    if positive.any():position.extend(torch.linalg.vector_norm(centers[positive]-batch[8][positive].float(),dim=-1).tolist())
    for k,(i,j) in enumerate(ids):
     if val[i]['visible'][j]==0 and val[i]['alt_visible'][j]==1:distractor_count+=1;distractor_correct+=int(visible[k].sigmoid()<.6)
   swap_correct=0
   for start in range(0,len(swap_ids),64):
    ids=swap_ids[start:start+64];original=validation_batch(ids);alternative=validation_batch(ids,True);_,_,h1=forward(original);_,_,h2=forward(alternative);c1=h1.softmax(-1)@coords;c2=h2.softmax(-1)@coords
    ok=(torch.linalg.vector_norm(c1-original[8].float(),dim=-1)<.12)&(torch.linalg.vector_norm(c2-alternative[8].float(),dim=-1)<.12)&(torch.linalg.vector_norm(c1-c2,dim=-1)>.08);swap_correct+=int(ok.sum())
  labels=np.asarray(labels);pred=np.asarray(pred);truth=np.asarray(truth);scores=np.asarray(scores);tp=int(((scores>=.6)&(truth==1)).sum());fp=int(((scores>=.6)&(truth==0)).sum());fn=int(((scores<.6)&(truth==1)).sum());precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn);balanced=float(np.mean([np.mean(pred[labels==k]==k) for k in np.unique(labels)]));move=np.isin(labels,[0,1]);movement=float(np.mean(np.isin(pred[move],[0,1,15]))) if move.any() else 0.;swap=swap_correct/max(1,len(swap_ids));identity=distractor_correct/max(1,distractor_count);error=float(np.mean(position))
  passed=precision>=.85 and recall>=.4 and balanced>=.3 and movement>=.3 and error<=.12 and swap>=.5 and identity>=.6
  row=dict(epoch=epoch+1,passed=bool(passed),visibility_precision=precision,visibility_recall=recall,balanced_action_accuracy=balanced,movement_recall=movement,position_error=error,reference_swap_accuracy=swap,reference_swap_samples=len(swap_ids),distractor_only_accuracy=identity,distractor_only_samples=distractor_count);history.append(row);print('REFERENCE_TRAIN',row,flush=True);rank=(int(passed),swap+identity,balanced,-error)
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2));payload=dict(config=baseline['config'],state_dict=net.state_dict(),baseline_checkpoint=a.baseline,validation=row,method='own reference-conditioned BC inspired by ROCKET-2, not a reproduction');torch.save(payload,out/'candidate.pt')
   if passed:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
