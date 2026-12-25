from pathlib import Path
import torch
r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/third_log_train_01');init=Path('/home/nxz/mc_hw/experiments/food_tools/runs/geometry_train_01/training/skills_geometry.pt')
base=torch.load(init,map_location='cpu');new=torch.load(r/'training/skills.pt',map_location='cpu')
for key in ('wood_config','wood_state_dict'):base[key]=new[key]
base.setdefault('metadata',{})['third_log_training']={'epochs':35,'source':'12 new seeds 1500-1511 plus 12 previous demonstrations','samples':new['metadata']['wood_samples'],'initial_checkpoint':str(init),'controller':'second log -> measured one-block approach -> third-log absolute pitch'}
torch.save(base,r/'training/skills_third_log.pt')
print('THIRD_LOG_MODEL_SAVED',flush=True)
