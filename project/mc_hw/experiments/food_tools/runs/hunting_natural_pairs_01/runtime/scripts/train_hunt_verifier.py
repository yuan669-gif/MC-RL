import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_verifier import CandidateVerifier,candidate_crop

def metrics(prob,data,threshold):
 truth=data['label'];pred=prob>=threshold;positive=truth==1;negative=truth==0;tp=int((pred&positive).sum());fp=int((pred&negative).sum());natural=positive&(data['domain']=='natural');flat=positive&(data['domain']=='flat')
 return dict(threshold=float(threshold),precision=tp/max(1,tp+fp),recall=tp/max(1,int(positive.sum())),natural_recall=float(pred[natural].mean()),flat_recall=float(pred[flat].mean()),background_false_positive_rate=float(pred[negative].mean()),true_positives=tp,false_positives=fp,positive_samples=int(positive.sum()),negative_samples=int(negative.sum()),natural_positive_samples=int(natural.sum()))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--base-checkpoint',required=True);ap.add_argument('--out',required=True);ap.add_argument('--epochs',type=int,default=80);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);data=Path(a.data);train=dict(np.load(data/'train.npz'));val=dict(np.load(data/'validation.npz'));torch.set_num_threads(2);torch.manual_seed(941);rng=np.random.default_rng(941);net=CandidateVerifier();opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-4);history=[];best=None;positive=np.flatnonzero(train['label']==1);negative=np.flatnonzero(train['label']==0);base=torch.load(a.base_checkpoint,map_location='cpu');val_crops=torch.as_tensor(np.stack([candidate_crop(im,c) for im,c in zip(val['pov'],val['center'])]))
 for epoch in range(a.epochs):
  net.train()
  for step in range(max(4,len(train['label'])//32)):
   ix=np.concatenate((rng.choice(positive,16),rng.choice(negative,16)));centers=train['center'][ix]+rng.uniform(-1/64,1/64,(len(ix),2));centers=np.clip(centers,0,1);crops=np.stack([candidate_crop(train['pov'][i],c) for i,c in zip(ix,centers)])
   if rng.random()<.5:crops=crops[:,:,::-1].copy()
   if rng.random()<.5:crops=np.clip(crops.astype(float)*rng.uniform(.9,1.1),0,255).astype(np.uint8)
   label=torch.as_tensor(train['label'][ix]).float();logit=net(torch.as_tensor(crops));loss=F.binary_cross_entropy_with_logits(logit,label);opt.zero_grad();loss.backward();opt.step()
  net.eval()
  with torch.no_grad():prob=net(val_crops).sigmoid().numpy()
  candidates=[metrics(prob,val,t) for t in np.arange(.2,.96,.025)]
  def passed(m):return m['precision']>=.9 and m['recall']>=.8 and m['natural_recall']>=.7 and m['flat_recall']>=.8 and m['background_false_positive_rate']<=.1
  qualified=[m for m in candidates if passed(m)];m=max(qualified,key=lambda x:(x['natural_recall'],x['recall'],x['precision'])) if qualified else max(candidates,key=lambda x:2*x['precision']*x['recall']/max(1e-6,x['precision']+x['recall']));row=dict(epoch=epoch+1,passed=bool(passed(m)),**m);history.append(row);rank=(int(row['passed']),row['natural_recall']+row['recall']-2*row['background_false_positive_rate'],row['precision']);print('VERIFIER_TRAIN',row,flush=True)
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2));payload=dict(base);payload.update(verifier_state_dict=net.state_dict(),verifier_threshold=m['threshold'],verifier_validation=row,controller_version=3);torch.save(payload,out/'candidate.pt')
   if row['passed']:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
