import argparse,json
from pathlib import Path
import numpy as np,torch
from mc_rl.imitation import load_demos,train_bc
from mc_rl.models import ActorCritic
from mc_rl.macros import MACROS
p=argparse.ArgumentParser();p.add_argument('--demos',nargs='+',required=True);p.add_argument('--base',required=True);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(71)
data=load_demos(a.demos)
allowed={'forward','forward_jump','back','turn_left','turn_right','turn_left_big','turn_right_big','look_up','look_down','look_level','attack'}
keep=np.asarray([MACROS[int(i)] in allowed for i in data['labels']])
data={k:v[keep] for k,v in data.items()}
data['mask'] &= np.asarray([n in allowed for n in MACROS])
base=torch.load(a.base,map_location='cpu')
model=ActorCritic(**base.get('food_config',base['wood_config']));model.load_state_dict(base.get('food_state_dict',base['wood_state_dict']))
print('FOOD_SAMPLES',len(data['labels']),dict(zip(*np.unique(data['labels'],return_counts=True))),flush=True)
model,hist=train_bc(data,model=model,epochs=40,lr=1e-4,balance=.5,batch_size=128,device='cpu',seed=71)
base['food_config']=model.config();base['food_state_dict']=model.state_dict()
base.setdefault('metadata',{})['food_training']={'samples':len(data['labels']),'epochs':40,'seed':71,'method':'privileged expert labels, standard RGB/inventory student; bounded daytime hunt'}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
torch.save(base,out/'skills_food.pt');(out/'food_bc_history.json').write_text(json.dumps(hist,indent=2));print('FOOD_MODEL_SAVED',flush=True)
