"""Selected frozen BC wood + safety, explicit recipes and learned survival."""
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parent
CODE=str(ROOT/'code')
if CODE not in sys.path:sys.path.insert(0,CODE)
torch.set_num_threads(1)
from final_bc_wood.skill_chain import load_skill_agent
agent=load_skill_agent(str(ROOT/'weights'/'best.pt'),device='cpu')
