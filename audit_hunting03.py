"""Validation-only error audit; does not open holdout or modify checkpoints."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.project));sys.path.insert(0,str(a.project/'scripts'))
from mc_rl.hunt_close_factor import FactorNet
from train_close_factor import load,predict,measure
torch.set_num_threads(1)
run=a.project/'runs/hunting_close_factor_03'
c=torch.load(run/'training/candidate.pt',map_location='cpu');net=FactorNet();net.load_state_dict(c['state_dict']);net.eval()
d=load(run/'validation');probs=predict(net,d)
at=c['validation']['alignment_threshold'];rt=c['validation']['attack_threshold']
truth=d[5]==1;align=probs['alignment'][:,1]>=at;attack=probs['attack'][:,1]>=rt;near=probs['range'][:,2]<.5;ready=align&attack&near
rows=[];offset=0
for f in sorted((run/'validation').glob('world_*.npz')):
 with np.load(f) as e:
  n=len(e['pov'])-3;s=slice(offset,offset+n);t=truth[s];r=ready[s]
  row=dict(world=f.stem,sequences=n,tp=int((t&r).sum()),fp=int((~t&r).sum()),fn=int((t&~r).sum()),positive=int(t.sum()),
           missed_alignment=int((t&~align[s]).sum()),missed_attack=int((t&~attack[s]).sum()),missed_range=int((t&~near[s]).sum()),
           alignment_positive=int(d[4][s].sum()),distance_known=int(d[3][s].sum()))
  if 'diagnostics' in e:
   diag=e['diagnostics'][3:];row['fp_ray_distance_median']=float(np.median(diag[~t&r,0])) if (~t&r).any() else None
   row['fn_yaw_error_abs_median']=float(np.median(np.abs(diag[t&~r,1]))) if (t&~r).any() else None
  rows.append(row);offset+=n
cuts=[]
for aa in [.5,.65,.8]:
 for rr in [.5,.65,.8,.9]:cuts.append(measure(probs,d,aa,rr))
result=dict(scope='validation only; holdout not opened',reproduced=measure(probs,d,at,rt),worlds=rows,
 gate_failures_on_positive=dict(total=int(truth.sum()),alignment=int((truth&~align).sum()),attack=int((truth&~attack).sum()),range=int((truth&~near).sum()),
    alignment_only=int((truth&~align&attack&near).sum()),attack_only=int((truth&align&~attack&near).sum()),range_only=int((truth&align&attack&~near).sum())),
 thresholds=cuts,label_consistency=dict(attack_without_alignment=int((truth&(d[4]==0)).sum())),
 alignment_confusion=[[int(((d[4]==i)&(align==bool(j))).sum()) for j in [0,1]] for i in [0,1]])
a.out.mkdir(parents=True,exist_ok=True);(a.out/'audit.json').write_text(json.dumps(result,indent=2));np.savez_compressed(a.out/'validation_predictions.npz',**probs)
print(json.dumps({k:v for k,v in result.items() if k!='thresholds'},indent=2))
