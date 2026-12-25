from pathlib import Path
from mc_rl.hunting import load_hunting_agent
ROOT=Path(__file__).resolve().parent
agent=load_hunting_agent(str(ROOT.parent/'training/hunt.pt'),str(ROOT/'frozen/bc_wood_safety/skills.pt'))
