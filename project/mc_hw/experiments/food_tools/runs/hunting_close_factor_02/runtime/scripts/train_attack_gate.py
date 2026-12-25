import argparse,json
from pathlib import Path
import numpy as np,torch
from mc_rl.food_gate import make_attack_gate
p=argparse.ArgumentParser();p.add_argument('--demos',nargs='+',required=True);p.add_argument('--base',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(93)
parts=[]
for path in a.demos:
 with np.load(path) as z:parts.append((z['pov'].copy(),z['attack_ready'].copy()))
# Hold out whole episodes, never randomly split neighbouring frames.
train=[v for i,v in enumerate(parts) if i%4!=3];val=[v for i,v in enumerate(parts) if i%4==3]
def tensors(parts):
 x=np.concatenate([v[0] for v in parts]);y=np.concatenate([v[1] for v in parts])
 return torch.tensor(x).permute(0,3,1,2).float()/255,torch.tensor(y).float()
x,y=tensors(train);vx,vy=tensors(val)
if y.sum()<10:raise RuntimeError('insufficient attack-ready positive samples')
net=make_attack_gate();opt=torch.optim.Adam(net.parameters(),lr=.0005)
pos_weight=(len(y)-y.sum())/y.sum();history=[]
for epoch in range(30):
 net.train()
 for ids in torch.randperm(len(y)).split(128):
  logits=net(x[ids]).reshape(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[ids],pos_weight=pos_weight)
  opt.zero_grad();loss.backward();opt.step()
 net.eval()
 with torch.no_grad():
  pred=net(vx).reshape(-1).sigmoid()>=.7;truth=vy>.5
  row={'epoch':epoch+1,'loss':float(loss),'val_tp':int((pred&truth).sum()),'val_fp':int((pred&~truth).sum()),'val_positive':int(truth.sum()),'val_predicted_positive':int(pred.sum())}
 history.append(row);print('GATE',row,flush=True)
data=torch.load(a.base,map_location='cpu');data['attack_gate']=net.state_dict()
data.setdefault('metadata',{})['attack_gate_training']={'train_samples':len(y),'positive':int(y.sum()),'validation_samples':len(vy),'heldout':'whole episodes','epochs':30,'history':history}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.save(data,out/'skills_food.pt');(out/'gate_history.json').write_text(json.dumps(history,indent=2))
