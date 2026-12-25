import argparse,json
from pathlib import Path
import numpy as np,torch
from mc_rl.log_patch import make_log_detector
p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',required=True);p.add_argument('--base',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(104);rng=np.random.default_rng(104)
groups=[[],[]];paths=sorted(p for root in a.roots for p in Path(root).glob('replays/*.npz'))
for n,path in enumerate(paths):
 with np.load(path) as z:
  trace=json.loads(str(z['meta']))['trace']
  for i,t in enumerate(trace):
   ray=t.get('ray') or ''
   if not ray.startswith('block:'):continue
   positive=ray.startswith('block:log@') or ray.startswith('block:log2@')
   if positive and t.get('pitch',0)>=-20:continue
   groups[int(n%5==4)].append((z['frames'][i,28:37,28:37].copy(),float(positive)))
def build(rows):
 pos=[r for r in rows if r[1]];neg=[r for r in rows if not r[1]]
 if not pos:raise RuntimeError('No upward log positives in episode split')
 neg=[neg[i] for i in rng.choice(len(neg),min(len(neg),8*len(pos)),replace=False)]
 rows=pos+neg
 return torch.tensor(np.stack([r[0] for r in rows])).permute(0,3,1,2).float()/255,torch.tensor([r[1] for r in rows])
x,y=build(groups[0]);vx,vy=build(groups[1]);print('UPWARD_SAMPLES',len(y),int(y.sum()),'VAL',len(vy),int(vy.sum()),flush=True)
base=torch.load(a.base,map_location='cpu');net=make_log_detector()
if 'visual_detector' in base:net.load_state_dict(base['visual_detector'])
opt=torch.optim.Adam(net.parameters(),lr=.0002);history=[];best=None;best_loss=float('inf')
for epoch in range(40):
 net.train()
 for ids in torch.randperm(len(y)).split(64):
  logits=net(x[ids]).reshape(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[ids],pos_weight=(len(y)-y.sum())/y.sum())
  opt.zero_grad();loss.backward();opt.step()
 net.eval()
 with torch.no_grad():
  logits=net(vx).reshape(-1);vl=float(torch.nn.functional.binary_cross_entropy_with_logits(logits,vy));pred=logits.sigmoid()>.8
  row={'epoch':epoch+1,'val_loss':vl,'tp':int((pred&(vy>0)).sum()),'fp':int((pred&(vy==0)).sum()),'positive':int(vy.sum())}
 if vl<best_loss:best_loss=vl;best={k:v.clone() for k,v in net.state_dict().items()}
 history.append(row);print('UPWARD_EPOCH',row,flush=True)
base['underside_detector']=best
base.setdefault('metadata',{})['upward_detector']={'positive_samples':int(y.sum()),'epochs':40,'labels':'training-only ray log hits with pitch<-20; upward view proxy, not guaranteed bottom faces','validation':'whole episodes','history':history}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.save(base,out/'skills_underside.pt');(out/'upward_history.json').write_text(json.dumps(history,indent=2))
