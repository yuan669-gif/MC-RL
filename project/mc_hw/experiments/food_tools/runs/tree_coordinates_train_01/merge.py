import torch
from pathlib import Path
r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01');b=torch.load('/home/nxz/mc_hw/experiments/food_tools/runs/third_log_train_01/training/skills_third_log.pt',map_location='cpu');n=torch.load(r/'training/skills.pt',map_location='cpu')
for k in ('wood_config','wood_state_dict'):b[k]=n[k]
torch.save(b,r/'training/skills_merged.pt')
