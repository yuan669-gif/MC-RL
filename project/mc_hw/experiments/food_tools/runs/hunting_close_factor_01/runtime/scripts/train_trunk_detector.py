"""Train a local RGB trunk detector using training-only expert ray labels.
No grids, rays or entity data are accessed during inference.
"""
from pathlib import Path
import sys,json,collections,argparse
import numpy as np,torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser();p.add_argument('--replay-root',default='/var/tmp/codex-mc2-runs');p.add_argument('--base',default='/var/tmp/codex-mc2-runs/skills_v2/skills.pt');p.add_argument('--out',default='/var/tmp/codex-mc2-runs/skills_v2/skills_visual.pt');args=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(42);rng=np.random.default_rng(42)
root=Path(args.replay_root);pos=[];neg=[]
for p in root.glob('**/replays/*.npz'):
 if '/validation' in str(p):continue
 with np.load(p)as z:
  meta=json.loads(str(z['meta']));frames=z['frames']
  for i,t in enumerate(meta.get('trace',[])):
   ray=t.get('ray') or ''
   if not ray.startswith('block:'):continue
   crop=frames[i,28:37,28:37].copy()
   if ray.startswith('block:log@'):
    pos.append(crop)
   else:
    neg.append(crop)
neg=[neg[i]for i in rng.choice(len(neg),min(len(neg),len(pos)*8),replace=False)]
# A compact fully convolutional classifier, 9x9 receptive field.
net=nn.Sequential(nn.Conv2d(3,24,3),nn.ReLU(),nn.Conv2d(24,24,3),nn.ReLU(),nn.Conv2d(24,16,3),nn.ReLU(),nn.Conv2d(16,1,3))
x=torch.tensor(np.stack(pos+neg)).permute(0,3,1,2).float()/255;y=torch.tensor([1.]*len(pos)+[0.]*len(neg))
# Hold out every fifth sample within each label for a diagnostic only.
val=torch.arange(len(y))%5==0;train=~val
opt=torch.optim.Adam(net.parameters(),lr=.001)
weights=torch.where(y[train]>0,torch.tensor(len(neg)/len(pos)),torch.tensor(1.))
for epoch in range(100):
 ids=torch.where(train)[0];ids=ids[torch.randperm(len(ids))]
 for mb in ids.split(128):
  bx=x[mb].clone()
  if epoch%2:bx=bx.flip(-1)
  bx=(bx*(.8+.4*torch.rand(len(mb),1,1,1))).clamp(0,1)
  logits=net(bx).reshape(-1);loss=nn.functional.binary_cross_entropy_with_logits(logits,y[mb],pos_weight=torch.tensor(len(neg)/len(pos)))
  opt.zero_grad();loss.backward();opt.step()
 if epoch%20==19:
  with torch.no_grad():
   pred=net(x[val]).reshape(-1).sigmoid();truth=y[val];recall=float((pred[truth>0]>.8).float().mean());fp=float((pred[truth==0]>.8).float().mean())
  print(epoch+1,float(loss),recall,fp,flush=True)
p=Path(args.base);data=torch.load(p,map_location='cpu');data['visual_detector']=net.state_dict();data['metadata']['visual_detector_training']={'positive_center_patches':len(pos),'negative_center_patches':len(neg),'epochs':100,'source':'training-only teacher ray annotation, center9x9RGB','validation_note':'correlated nearby frames, diagnostic only, not generalization evidence'};torch.save(data,args.out);print('SAVED',args.out,flush=True)
