from pathlib import Path
import torch,json,hashlib
r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01');w=r/'weights';m=torch.load(w/'mask.pt',map_location='cpu');m['baseline_checkpoint']=str(w/'baseline.pt');torch.save(m,w/'mask.pt');d=torch.load(w/'detector.pt',map_location='cpu');d['baseline_checkpoint']=str(w/'baseline.pt');d['mask_checkpoint']=str(w/'mask.pt');torch.save(d,w/'detector.pt');print('LOCAL_MODEL_CHAIN_READY')
