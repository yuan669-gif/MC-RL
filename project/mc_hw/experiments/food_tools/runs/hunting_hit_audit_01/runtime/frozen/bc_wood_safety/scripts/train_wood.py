import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mc_rl.imitation import load_demos,train_bc
from mc_rl.features import task_of_vectors,core_vector_size
from mc_rl.macros import MACROS,MACRO_INDEX
from mc_rl.models import load_checkpoint
from mc_rl.tasks import TASK_INDEX,TASKS

p=argparse.ArgumentParser();p.add_argument('--demos',nargs='+',required=True);p.add_argument('--run',required=True);p.add_argument('--init',required=True);p.add_argument('--survival',required=True);p.add_argument('--epochs',type=int,default=35);a=p.parse_args()
torch.set_num_threads(1);run=Path(a.run);run.mkdir(parents=True,exist_ok=True)
data=load_demos(a.demos);tasks=task_of_vectors(data['vec'])
allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','chop','attack'}
ids=[MACRO_INDEX[n] for n in allowed]
keep=np.isin(tasks,[TASK_INDEX[n] for n in ['wood','craft','tools','hunt','eat']]) & np.isin(data['labels'],ids)
data={k:v[keep] for k,v in data.items()}
# Teacher movement while searching for animals is a different objective; use only wood/craft/tools.
selected_tasks=tasks[keep];keep=np.isin(selected_tasks,[TASK_INDEX[n] for n in ['wood','craft','tools']])
data={k:v[keep] for k,v in data.items()}
start=core_vector_size()-len(TASKS)
data['vec'][:,start:start+len(TASKS)]=0;data['vec'][:,start+TASK_INDEX['wood']]=1
# Task-specific training mask matches inference restriction.
mask=np.asarray([n in allowed for n in MACROS]);data['mask'] &= mask
print('WOOD_TRAINING_SAMPLES',len(data['labels']),{MACROS[i]:int(n)for i,n in enumerate(np.bincount(data['labels'],minlength=len(MACROS)))if n},flush=True)
initial=torch.load(a.init,map_location='cpu')
if 'wood_config' in initial:
 from mc_rl.models import ActorCritic
 model=ActorCritic(**initial['wood_config']);model.load_state_dict(initial['wood_state_dict'])
else:model,_=load_checkpoint(a.init,'cpu')
model,hist=train_bc(data,model=model,epochs=a.epochs,lr=1e-4,device='cpu',balance=.35,batch_size=128,seed=21)
survival_data=torch.load(a.survival,map_location='cpu')
if 'survival_config' in survival_data:
 from mc_rl.models import ActorCritic
 surv=ActorCritic(**survival_data['survival_config']);surv.load_state_dict(survival_data['survival_state_dict'])
else:surv,_=load_checkpoint(a.survival,'cpu')
checkpoint={'wood_config':model.config(),'wood_state_dict':model.state_dict(),'survival_config':surv.config(),'survival_state_dict':surv.state_dict(),'agent_config':{'seed':0,'wood_deadline':10000},'metadata':{'method':'learned wood navigation + explicit recipe rules + learned survival','additional_training':True,'prior_online_decisions':61777,'prior_online_episodes':100,'wood_samples':len(data['labels']),'epochs':a.epochs}}
torch.save(checkpoint,run/'skills.pt');(run/'bc_history.json').write_text(json.dumps(hist,indent=2));(run/'training.json').write_text(json.dumps(checkpoint['metadata'],indent=2));print('SKILLS_MODEL_SAVED',run/'skills.pt',flush=True)
