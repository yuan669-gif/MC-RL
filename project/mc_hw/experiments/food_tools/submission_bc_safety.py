from pathlib import Path
from mc_rl.skill_chain import load_skill_agent
agent=load_skill_agent(str(Path(__file__).resolve().parent/'weights'/'bc_safety_candidate.pt'))
