import torch
from pathlib import Path
r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/tree_recovery_train_02');base=torch.load('/home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01/model/skills_underside.pt',map_location='cpu');new=torch.load(r/'training/skills.pt',map_location='cpu')
for key in ('wood_config','wood_state_dict'):base[key]=new[key]
base.setdefault('metadata',{})['recovery_training']={'method':'70% expert / 30% student state collection; expert labels','epochs':35,'new_train_seeds':'1700-1711'}
torch.save(base,r/'training/skills_recovery.pt')
