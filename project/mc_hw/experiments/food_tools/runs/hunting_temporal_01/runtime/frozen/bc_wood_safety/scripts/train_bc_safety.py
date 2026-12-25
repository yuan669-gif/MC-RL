import argparse,json
from pathlib import Path
import numpy as np,torch
from mc_rl.imitation import load_demos,train_bc
from mc_rl.models import to_tensors,ActorCritic
from mc_rl.macros import MACROS
from mc_rl.features import task_of_vectors,core_vector_size
from mc_rl.tasks import TASK_INDEX,TASKS
p=argparse.ArgumentParser();p.add_argument('--demos',nargs='+',required=True);p.add_argument('--base',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
base=torch.load(a.base,map_location='cpu')
original=base['metadata']['reference_bc_experiment']
old=set(original['train_episodes']+original['heldout_episodes'])
new=sorted(p for p in a.demos if p not in old)
train_paths=original['train_episodes']+new[:-2]
val_paths=original['heldout_episodes']+new[-2:]
allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','chop','attack'}
def prepare(paths):
 d=load_demos(paths);tasks=task_of_vectors(d['vec'])
 keep=np.isin(tasks,[TASK_INDEX[n] for n in ('wood','craft','tools')]) & np.asarray([MACROS[int(i)] in allowed for i in d['labels']])
 d={k:v[keep] for k,v in d.items()};start=core_vector_size()-len(TASKS)
 d['vec'][:,start:start+len(TASKS)]=0;d['vec'][:,start+TASK_INDEX['wood']]=1
 d['mask'] &= np.asarray([n in allowed for n in MACROS])
 return d
data=prepare(train_paths);val=prepare(val_paths)
print('BASELINE_SAMPLES',len(data['labels']),'HELDOUT',len(val['labels']),flush=True)
model=ActorCritic(**base['wood_config']);model.load_state_dict(base['wood_state_dict'])
model,hist=train_bc(data,model=model,arch='cnn',epochs=35,lr=5e-5,balance=.35,batch_size=128,device='cpu',seed=309)
model.eval();correct=0
with torch.no_grad():
 for start in range(0,len(val['labels']),128):
  end=start+128;b={k:v[start:end] for k,v in val.items() if k!='labels'}
  pred,_,_=model.act(to_tensors(b,'cpu'),deterministic=True)
  correct+=int((pred.cpu().numpy()==val['labels'][start:end]).sum())
base=torch.load(a.base,map_location='cpu');base['wood_config']=model.config();base['wood_state_dict']=model.state_dict();base['learned_wood_only']=True
meta={'method':'self-implemented discrete RGB + standard-state behavioral cloning fine-tuned with safety-intervened state collection; learned wood controller plus recipe rules','reference':'https://github.com/KarolisRam/MineRL2021-Intro-baselines','external_code_copied':False,'external_weights':False,'external_data':False,'epochs':35,'train_samples':len(data['labels']),'heldout_samples':len(val['labels']),'heldout_action_accuracy':correct/max(1,len(val['labels'])),'train_episodes':train_paths,'heldout_episodes':val_paths,'note':'action accuracy is diagnostic, not task success'}
base.setdefault('metadata',{})['reference_bc_experiment']=meta
torch.save(base,out/'skills_bc_safety.pt');(out/'training.json').write_text(json.dumps(meta,indent=2));(out/'bc_history.json').write_text(json.dumps(hist,indent=2))
print('REFERENCE_BC_SAVED',meta['heldout_action_accuracy'],flush=True)
