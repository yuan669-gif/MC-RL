from pathlib import Path
import torch
root=Path('/home/nxz/mc_hw/experiments/food_tools');run=Path('/home/nxz/mc_hw/experiments/food_tools/runs/geometry_train_01')
base=torch.load(root/'weights/original.pt',map_location='cpu')
trained=torch.load(run/'training/skills.pt',map_location='cpu')
for key in ('wood_config','wood_state_dict'):base[key]=trained[key]
base.setdefault('metadata',{})['geometry_training']=trained['metadata']
torch.save(base,run/'training/skills_geometry.pt')
print('GEOMETRY_MODEL_SAVED',flush=True)
