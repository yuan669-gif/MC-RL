"""User-selected hunting development entry, including frozen BC wood and safety."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
FROZEN=ROOT/'frozen/hunting_detection_01'
sys.path.insert(0,str(FROZEN/'runtime'))
from mc_rl.hunt_detection import load_detection_agent
agent=load_detection_agent(str(FROZEN/'detector.pt'),str(FROZEN/'runtime/frozen/bc_wood_safety/skills.pt'))
