"""Development comparison entry only; selected final wood entry is unchanged."""
from pathlib import Path
from mc_rl.hunting import load_hunting_agent
ROOT=Path(__file__).resolve().parent
agent=load_hunting_agent(str(ROOT/'runs/hunting_temporal_05/training/model_tracking.pt'),str(ROOT/'frozen/bc_wood_safety/skills.pt'))
