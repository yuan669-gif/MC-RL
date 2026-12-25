import torch
from pathlib import Path
b=Path('/home/nxz/AI_homework/524030910030/524030910030');r=Path('/home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v3_20261127')
original=torch.load(b/'weights/best.pt',map_location='cpu')
food=torch.load(b/'results/retrain_food_v2_20261127/model/skills_food.pt',map_location='cpu')
for k in ('food_config','food_state_dict'):original[k]=food[k]
original.setdefault('metadata',{})['candidate_note']='original wood/detector/survival plus v2 food; v3 controller and attack gate training'
torch.save(original,r/'bootstrap.pt')
