"""Offline RGB+mask BC. Labels are training-only projections, never policy inputs."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_mask import MaskHuntNet,RegionTracker,segment_region,MASK_ACTIONS

def prepare(source):
 episodes=[];stats=dict(frames=0,tracked=0,correct_tracks=0,mask_frames=0)
 for file in sorted(Path(source).glob('reference_*.npz')):
  e=dict(np.load(file));masks=[];tracker=RegionTracker()
  for j,image in enumerate(e['pov']):
   visible=e['visible'][j]==1;center=e['center'][j];mask=tracker.update(image,int(e['ticks'][j]));stats['frames']+=1
   if mask.sum()>=8:
    stats['tracked']+=1;ys,xs=np.nonzero(mask);correct=bool(visible and np.linalg.norm(np.array([xs.mean()/64,ys.mean()/64])-center)<.12);stats['correct_tracks']+=int(correct)
    if not correct:tracker.reset();mask=np.zeros((64,64),np.uint8)
   # Teacher-prompted masks supplement propagated masks; weak labels, not SAM-2 masks.
   if mask.sum()<8 and visible:
    tracker.arm(image,int(e['ticks'][j]),center);mask=tracker.mask.copy() if tracker.mask is not None else np.zeros((64,64),np.uint8)
   stats['mask_frames']+=int(mask.sum()>=8);masks.append(mask)
  e['masks']=np.stack(masks);episodes.append(e)
 stats['tracking_precision']=stats['correct_tracks']/max(1,stats['tracked']);return episodes,stats

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--baseline',required=True);ap.add_argument('--out',required=True);ap.add_argument('--epochs',type=int,default=40);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(314);rng=np.random.default_rng(314)
 train,ts=prepare(a.train);val,vs=prepare(a.validation);(out/'mask_quality.json').write_text(json.dumps(dict(train=ts,validation=vs,weak_labels=True,tracker='GrabCut+forward_backward_LK_RANSAC',sam2=False),indent=2));print('MASK_QUALITY',ts,vs,flush=True)
 if len(train)<6 or len(val)<3:raise RuntimeError('Insufficient whole-episode coverage')
 baseline=torch.load(a.baseline,map_location='cpu');net=MaskHuntNet(baseline['config']);net.initialize(baseline);opt=torch.optim.Adam(net.parameters(),lr=1e-4)
 # Train the prompted action policy on valid target masks; missing masks use the frozen acquisition policy at inference.
 ids=[(i,j) for i,e in enumerate(train) for j in range(len(e['labels'])) if e['visible'][j]==1 and e['masks'][j].sum()>=8];v_ids=[(i,j) for i,e in enumerate(val) for j in range(len(e['labels'])) if e['visible'][j]==1 and e['masks'][j].sum()>=8]
 if len(ids)<100 or len(v_ids)<50:raise RuntimeError('Insufficient valid mask examples')
 counts=np.bincount([int(train[i]['labels'][j]) for i,j in ids],minlength=len(MASK_ACTIONS));weights=torch.tensor(np.minimum(5.,np.sqrt(max(counts.max(),1)/np.maximum(counts,1))),dtype=torch.float32)
 def batch(group,selection,drop=False,zero=False):
  images=[];masks=[];vectors=[];labels=[]
  for i,j in selection:
   e=group[i];ix=np.maximum(np.arange(j-7,j+1),0);m=e['masks'][ix].copy()
   if zero or (drop and rng.random()<.15):m[:]=0
   images.append(e['pov'][ix]);masks.append(m);vectors.append(e['vec'][ix]);labels.append(e['labels'][j])
  return torch.as_tensor(np.stack(images)),torch.as_tensor(np.stack(masks)),torch.as_tensor(np.stack(vectors)).float(),torch.as_tensor(np.array(labels)).long()
 history=[];best=None
 for epoch in range(a.epochs):
  net.train();rng.shuffle(ids)
  for start in range(0,len(ids),32):
   image,mask,vec,label=batch(train,ids[start:start+32],drop=True);loss=F.cross_entropy(net(image,mask,vec),label,weight=weights);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();pred=[];labels=[];zero_pred=[];deltas=[]
  with torch.no_grad():
   for start in range(0,len(v_ids),32):
    chosen=v_ids[start:start+32];image,mask,vec,label=batch(val,chosen);logits=net(image,mask,vec);empty=net(image,torch.zeros_like(mask),vec);pred.extend(logits.argmax(-1).tolist());zero_pred.extend(empty.argmax(-1).tolist());labels.extend(label.tolist());deltas.extend((logits.softmax(-1)-empty.softmax(-1)).abs().sum(-1).tolist())
  pred=np.array(pred);labels=np.array(labels);zero_pred=np.array(zero_pred);balanced=float(np.mean([np.mean(pred[labels==k]==k) for k in np.unique(labels)]));empty_balanced=float(np.mean([np.mean(zero_pred[labels==k]==k) for k in np.unique(labels)]));att=labels==MASK_ACTIONS.index('attack');attack_recall=float(np.mean(pred[att]==labels[att])) if att.any() else 0.;dependence=float(np.mean(deltas));passed=balanced>=.4 and attack_recall>=.4 and vs['tracking_precision']>=.8 and vs['tracked']>=30 and dependence>=.05 and balanced>=empty_balanced+.03
  row=dict(epoch=epoch+1,passed=bool(passed),balanced_action_accuracy=balanced,attack_recall=attack_recall,empty_mask_balanced_accuracy=empty_balanced,mask_probability_change=dependence,validation_samples=len(v_ids),tracking_precision=vs['tracking_precision']);history.append(row);print('MASK_TRAIN',row,flush=True);rank=(int(passed),balanced,attack_recall)
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2));payload=dict(config=baseline['config'],state_dict=net.state_dict(),baseline_checkpoint=a.baseline,validation=row,method='ROCKET-1-inspired RGB+mask local CPU adaptation, not official ROCKET-1/SAM-2');torch.save(payload,out/'candidate.pt')
   if passed:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
