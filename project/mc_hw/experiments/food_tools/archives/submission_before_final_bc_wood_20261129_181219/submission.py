"""Submission v2: learned RGB/wood skill, explicit crafting, learned survival."""
from pathlib import Path
import torch
torch.set_num_threads(1)
from mc_rl.skill_chain import load_skill_agent
agent=load_skill_agent(str(Path(__file__).resolve().parent/'weights'/'best.pt'),device='cpu')
