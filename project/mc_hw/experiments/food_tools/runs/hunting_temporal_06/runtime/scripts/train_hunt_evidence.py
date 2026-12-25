import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunting import HuntNet
from train_hunting_components import calibrate

def visibility_calibration(prob,truth):
 options=[]
 for threshold in np.linspace(.2,.95,31):
  pred=prob>=threshold;tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
  if tp>=8 and precision>=.85 and recall>=.4:options.append((recall,precision,float(threshold)))
 return dict(passed=bool(options),recall=max(options)[0] if options else 0.,precision=max(options)[1] if options else 0.,threshold=max(options)[2] if options else None)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--validation',required=True);ap.add_argument('--base',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 torch.set_num_threads(2);torch.manual_seed(106);rng=np.random.default_rng(106);base=torch.load(a.base,map_location='cpu');net=HuntNet(**base['ready_config']);net.load_state_dict(base['ready_state_dict']);opt=torch.optim.Adam(net.parameters(),lr=5e-5)
 train=[dict(np.load(f)) for f in sorted(Path(a.train).glob('evidence_*.npz'))];val=[dict(np.load(f)) for f in sorted(Path(a.validation).glob('evidence_*.npz'))]
 if sum(e['ready'].sum() for e in train)<12 or sum(e['ready'].sum() for e in val)<4:raise RuntimeError('Insufficient ray-confirmed positives')
 def batches(group,training):
  ids=[(i,j) for i,e in enumerate(group) for j in range(len(e['ready']))]
  if training:
   pos=[x for x in ids if group[x[0]]['ready'][x[1]]];hard=[x for x in ids if group[x[0]]['category'][x[1]]=='near_misaligned' and not group[x[0]]['ready'][x[1]]];other=[x for x in ids if not group[x[0]]['ready'][x[1]]]
   ids=[(pos if k%3==0 else hard if k%3==1 and hard else other)[int(rng.integers(len(pos if k%3==0 else hard if k%3==1 and hard else other)))] for k in range(len(ids))];rng.shuffle(ids)
  for start in range(0,len(ids),48):
   pv=[];ve=[];vi=[];rd=[]
   for i,j in ids[start:start+48]:
    e=group[i];ix=np.maximum(np.arange(j-7,j+1),0);pv.append(e['pov'][ix]);ve.append(e['vec'][ix]);vi.append(e['visible'][j]);rd.append(e['ready'][j])
   yield [torch.as_tensor(np.asarray(x)) for x in (pv,ve,vi,rd)]
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=None;history=[]
 for epoch in range(30):
  net.train()
  for pv,ve,vi,rd in batches(train,True):
   _,phase,ready=net(pv,ve.float());known=vi>=0;vl=F.binary_cross_entropy_with_logits(phase[known,1],vi[known].float()) if known.any() else ready.sum()*0
   loss=F.binary_cross_entropy_with_logits(ready,rd.float())+vl;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval();vp=[];vt=[];rp=[];rt=[];all_visible=[]
  with torch.no_grad():
   for pv,ve,vi,rd in batches(val,False):
    _,phase,ready=net(pv,ve.float());known=vi>=0;vp.extend(phase[known,1].sigmoid().tolist());vt.extend(vi[known].bool().tolist());rp.extend(ready.sigmoid().tolist());rt.extend(rd.bool().tolist());all_visible.extend(phase[:,1].sigmoid().tolist())
  v=visibility_calibration(np.array(vp),np.array(vt));joint_ready=np.asarray(rp).copy()
  if v['passed']:joint_ready[np.asarray(all_visible)<v['threshold']]=0.
  else:joint_ready[:]=0.
  attack=calibrate(joint_ready,rt);row=dict(epoch=epoch+1,passed=v['passed'] and attack['passed'],visibility=v,attack=attack);history.append(row);print('EVIDENCE_TRAIN',row,flush=True)
  rank=(int(row['passed']),attack['recall']+v['recall'],attack['precision'])
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2))
   if row['passed']:
    result=dict(base);result.update(ready_config=net.config(),ready_state_dict=net.state_dict(),attack_threshold=attack['threshold'],visibility_threshold=v['threshold'],evidence_guard_enabled=True,tracking_enabled=True);torch.save(result,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
