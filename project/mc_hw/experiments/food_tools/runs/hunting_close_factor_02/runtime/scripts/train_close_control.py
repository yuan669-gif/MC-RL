import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_close_net import CloseNet

def load(path):
 rows=[]
 for f in sorted(Path(path).glob('world_*.npz')):
  e=dict(np.load(f))
  for j in range(3,len(e['pov'])):rows.append((e['pov'][j-3:j+1],e['scalars'][j-3:j+1],int(e['label'][j])))
 if not rows:raise RuntimeError('No close-control sequence samples')
 image,scalar,label=map(np.stack,zip(*rows));return image,scalar,label

def measure(prob,truth,t):
 pred=prob.argmax(1);attack=prob[:,2]>=t;positive=truth==2;tp=int((attack&positive).sum());fp=int((attack&~positive).sum());return dict(attack_threshold=float(t),attack_precision=tp/max(1,tp+fp),attack_recall=tp/max(1,int(positive.sum())),attack_positive=int(positive.sum()),attack_false_positive=fp,approach_recall=float((pred[truth==0]==0).mean()) if (truth==0).any() else 0.,stop_aim_recall=float((pred[truth==1]==1).mean()) if (truth==1).any() else 0.)
def passed(m):return bool(m['attack_positive']>=20 and m['attack_precision']>=.9 and m['attack_recall']>=.5 and m['approach_recall']>=.5 and m['stop_aim_recall']>=.5)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=30);a=ap.parse_args();run=Path(a.run);out=run/'training';out.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(20261203);rng=np.random.default_rng(20261203);x,s,y=load(run/'train');vx,vs,vy=load(run/'validation');net=CloseNet();opt=torch.optim.AdamW(net.parameters(),lr=2e-4);pools=[np.flatnonzero(y==k) for k in range(3)]
 if any(len(v)<10 for v in pools):raise RuntimeError('Insufficient approach/aim/attack labels; inspect collection, do not deploy')
 history=[];best=None
 for epoch in range(a.epochs):
  net.train()
  for _ in range(max(20,len(y)//48)):
   ids=np.concatenate([rng.choice(pool,16) for pool in pools]);logits=net(torch.as_tensor(x[ids]),torch.as_tensor(s[ids]));loss=F.cross_entropy(logits,torch.as_tensor(y[ids]).long());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
  net.eval();prob=[]
  with torch.no_grad():
   for start in range(0,len(vy),64):prob.extend(net(torch.as_tensor(vx[start:start+64]),torch.as_tensor(vs[start:start+64])).softmax(-1).numpy())
  prob=np.array(prob);choices=[measure(prob,vy,t) for t in np.arange(.5,.96,.05)];m=max(choices,key=lambda m:(int(passed(m)),m['attack_precision']*m['attack_recall'],m['stop_aim_recall']));rank=(int(passed(m)),m['attack_precision']*m['attack_recall'],m['stop_aim_recall']);row=dict(epoch=epoch+1,passed=passed(m),**m);history.append(row)
  if best is None or rank>best:best=rank;torch.save(dict(state_dict=net.state_dict(),validation=row),out/'candidate.pt');(out/'result.json').write_text(json.dumps(row,indent=2))
  (out/'history.json').write_text(json.dumps(history,indent=2));print('CLOSE_TRAIN',row,flush=True)
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
