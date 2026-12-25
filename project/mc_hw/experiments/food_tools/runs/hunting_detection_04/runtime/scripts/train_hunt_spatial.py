import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_spatial import SpatialHuntNet

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--baseline',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 torch.set_num_threads(2);torch.manual_seed(107);rng=np.random.default_rng(107);net=SpatialHuntNet();opt=torch.optim.Adam(net.parameters(),lr=3e-4)
 def load(folder):
  episodes=[dict(np.load(f)) for f in sorted(Path(folder).glob('spatial_*.npz'))]
  return {k:np.concatenate([e[k] for e in episodes]) for k in episodes[0]}
 train=load(a.train);val=load(a.validation)
 for d in (train,val):
  if np.sum(d['present']==1)<100 or np.sum(d['present']==0)<40:raise RuntimeError('Insufficient spatial target coverage')
 coords=torch.tensor([[(x+.5)/16,(y+.5)/16] for y in range(16) for x in range(16)])
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=None;history=[]
 for epoch in range(45):
  net.train();ids=rng.permutation(len(train['pov']))
  for start in range(0,len(ids),64):
   ix=ids[start:start+64];pred=net(torch.tensor(train['pov'][ix]));presence=torch.tensor(train['present'][ix],dtype=torch.float);known=presence>=0;positive=presence==1
   loss=F.binary_cross_entropy_with_logits(pred['present'][known],presence[known]) if known.any() else pred['present'].sum()*0
   if positive.any():
    center=torch.tensor(train['center'][ix][positive],dtype=torch.float);dist=torch.tensor(train['distance'][ix][positive],dtype=torch.float).clamp(.3,20)
    gaussian=(-((coords[None]-center[:,None])**2).sum(-1)/(2*.055**2)).softmax(-1)
    loss+=(-(gaussian*pred['heat'][positive].log_softmax(-1)).sum(-1)).mean()+.4*F.smooth_l1_loss(pred['log_distance'][positive],dist.log())+.3*F.cross_entropy(pred['kind'][positive],torch.tensor(train['kind'][ix][positive],dtype=torch.long))
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();prob=[];errors=[];ranges=[]
  with torch.no_grad():
   for start in range(0,len(val['pov']),128):
    pred=net(torch.tensor(val['pov'][start:start+128]));prob.extend(pred['present'].sigmoid().tolist());positive=val['present'][start:start+128]==1
    if positive.any():
     centers=pred['heat'].softmax(-1)@coords;errors.extend(torch.linalg.vector_norm(centers[positive]-torch.tensor(val['center'][start:start+128][positive]),dim=-1).tolist());ranges.extend((pred['log_distance'][positive]-torch.tensor(val['distance'][start:start+128][positive]).log()).abs().tolist())
  truth=val['present'];prob=np.asarray(prob);known=truth>=0;tp=int(((prob>=.65)&(truth==1)).sum());fp=int(((prob>=.65)&(truth==0)).sum());fn=int(((prob<.65)&(truth==1)).sum());precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn);position=float(np.mean(errors));distance=float(np.mean(ranges));passed=precision>=.85 and recall>=.4 and position<=.06 and distance<=.6
  row=dict(epoch=epoch+1,passed=bool(passed),presence_threshold=.65,precision=precision,recall=recall,mean_position_error=position,mean_log_distance_error=distance);history.append(row);print('SPATIAL_TRAIN',row,flush=True);rank=(int(passed),-position,precision)
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2));payload=dict(state_dict=net.state_dict(),presence_threshold=.65,baseline_checkpoint=a.baseline,validation=row);torch.save(payload,out/'candidate.pt')
   if passed:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
