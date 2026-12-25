import torch
from pathlib import Path
r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/two_trees_train_01');b=torch.load('/home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01/model/skills_underside.pt',map_location='cpu');n=torch.load(r/'training/skills.pt',map_location='cpu')
for k in ('wood_config','wood_state_dict'):b[k]=n[k]
b.setdefault('metadata',{})['two_tree_training']={'epochs':35,'new_seeds':'1800-1811','goal':'two logs per tree, four total, sword and pickaxe'}
torch.save(b,r/'training/skills_two_trees.pt')
