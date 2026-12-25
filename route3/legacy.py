"""Frozen team 64x64 CNN. Do not alter the original checkpoints."""
from pathlib import Path
import torch
from mc_rl.models import ActorCritic
from mc_rl.macros import NUM_MACROS

RUN=Path(__file__).resolve().parent.parent/'project/mc_hw/runs/full_run'
DEFAULT=RUN/'ppo/last.pt'
WEIGHTS={'dapg': DEFAULT, 'bc': RUN/'bc/bc.pt'}
def load_frozen(path=DEFAULT):
    data=torch.load(path,map_location='cpu',weights_only=True)
    cfg=data['config']
    assert cfg['arch']=='cnn' and cfg['vec_dim']==61 and cfg['num_actions']==NUM_MACROS==33
    model=ActorCritic(**cfg)
    params={k.replace('pov.net.7.','pov.net.8.'):v for k,v in data['state_dict'].items()}
    model.load_state_dict(params,strict=True)
    return model.eval().requires_grad_(False),data['extra']
