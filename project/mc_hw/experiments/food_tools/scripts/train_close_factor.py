"""Masked distance supervision, independent alignment/attack losses; all-task selection."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_close_factor import FactorNet,rank_metrics

def load(path):
 rows=[]
 for file in sorted(Path(path).glob('world_*.npz')):
  e=dict(np.load(file))
  for j in range(3,len(e['pov'])):rows.append((e['pov'][j-3:j+1],e['scalars'][j-3:j+1],e['range_label'][j],e['range_known'][j],e['alignment'][j],e['attackable'][j]))
 if not rows:raise ValueError('No factor sequences')
 return tuple(np.stack(v) for v in zip(*rows))
def predict(net,data):
 out={k:[] for k in ['range','alignment','attack']}
 with torch.no_grad():
  for start in range(0,len(data[0]),64):
   p=net(torch.as_tensor(data[0][start:start+64]),torch.as_tensor(data[1][start:start+64]))
   for k in out:out[k].extend(p[k].softmax(-1).numpy())
 return {k:np.array(v) for k,v in out.items()}
def measure(prob,data,at,rt):
 _,_,r,known,aligned,attack=data;pred=prob['range'].argmax(1);supports=[int(np.sum(known&(r==k))) for k in range(3)];rec=[float((pred[known&(r==k)]==k).mean()) if supports[k] else 0. for k in range(3)];alignment_pred=prob['alignment'][:,1]>=at;ready=(prob['attack'][:,1]>=rt)&alignment_pred&(prob['range'][:,2]<.5);truth=attack==1;tp=int((ready&truth).sum());fp=int((ready&~truth).sum());close=known&(r!=2);far=known&(r==2);alignment_rec=[float((alignment_pred[aligned==k]==bool(k)).mean()) if (aligned==k).any() else 0. for k in [0,1]]
 return dict(alignment_threshold=float(at),attack_threshold=float(rt),range_support=supports,range_recall=rec,range_min_recall=min(rec),approach_recall=float((prob['range'][far,2]>=.65).mean()) if far.any() else 0.,stop_recall=float((prob['range'][close,2]<.65).mean()) if close.any() else 0.,alignment_balanced_accuracy=float(np.mean(alignment_rec)),attack_positive=int(truth.sum()),attack_precision=tp/max(1,tp+fp),attack_recall=tp/max(1,int(truth.sum())),attack_false_positive=fp)
def loss_value(output,data,ids):
 known=torch.as_tensor(data[3][ids]);labels=torch.as_tensor(data[2][ids]).long();distance=F.cross_entropy(output['range'][known],labels[known]) if known.any() else output['range'].sum()*0
 return distance+F.cross_entropy(output['alignment'],torch.as_tensor(data[4][ids]).long())+F.cross_entropy(output['attack'],torch.as_tensor(data[5][ids]).long())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=30);a=ap.parse_args();run=Path(a.run);out=run/'training';out.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(20261203);rng=np.random.default_rng(20261203);train=load(run/'train');val=load(run/'validation');pools=[np.flatnonzero(train[3]&(train[2]==k)) for k in range(3)]+[np.flatnonzero(train[4]==k) for k in [0,1]]+[np.flatnonzero(train[5]==k) for k in [0,1]]
 (out/'data_summary.json').write_text(json.dumps(dict(train_sequences=len(train[0]),validation_sequences=len(val[0]),task_pool_sizes=[len(v) for v in pools],unknown_distance_excluded=True,inputs='RGB + pitch + detector candidate center/confidence only'),indent=2))
 if any(len(v)<10 for v in pools):
  (out/'result.json').write_text(json.dumps(dict(passed=False,reason='insufficient_task_label_support')));(out/'gate.txt').write_text('FAIL');return
 net=FactorNet();manifest=json.loads((run/'experiment.json').read_text())
 if manifest.get('initial_close_checkpoint'):net.load_state_dict(torch.load(manifest['initial_close_checkpoint'],map_location='cpu')['state_dict'])
 optimizer=torch.optim.AdamW(net.parameters(),lr=2e-4);best=None;history=[]
 for epoch in range(a.epochs):
  net.train();losses=[]
  for _ in range(max(20,len(train[0])//56)):
   ids=np.concatenate([rng.choice(pool,8) for pool in pools]);output=net(torch.as_tensor(train[0][ids]),torch.as_tensor(train[1][ids]));loss=loss_value(output,train,ids);optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step();losses.append(float(loss))
  net.eval();prob=predict(net,val);choices=[measure(prob,val,at,rt) for at in [.5,.65,.8] for rt in [.5,.65,.8,.9]];m=max(choices,key=rank_metrics);rank=rank_metrics(m);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),passed=bool(rank[0]),**m);history.append(row)
  if best is None or rank>best:best=rank;torch.save(dict(state_dict=net.state_dict(),validation=row),out/'candidate.pt');(out/'result.json').write_text(json.dumps(row,indent=2))
  (out/'history.json').write_text(json.dumps(history,indent=2));print('CLOSE_FACTOR_TRAIN',row,flush=True)
 c=torch.load(out/'candidate.pt',map_location='cpu');net.load_state_dict(c['state_dict']);net.eval();holdout=load(run/'holdout');m=measure(predict(net,holdout),holdout,c['validation']['alignment_threshold'],c['validation']['attack_threshold']);passed=bool(c['validation']['passed'] and rank_metrics(m)[0]);result=dict(passed=passed,selected_epoch=c['validation']['epoch'],validation=c['validation'],holdout=m,holdout_used_for_selection=False);(out/'result.json').write_text(json.dumps(result,indent=2));(out/'gate.txt').write_text('PASS' if passed else 'FAIL')
if __name__=='__main__':main()
