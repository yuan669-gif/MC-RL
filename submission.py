"""Route-4 custom hybrid entry point.

The frozen route3 teacher provides high-level control and HomeShaft/HuntLine
behaviour; the learned component is the 24-map Opening BC selector.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for p in (HERE / 'project' / 'mc_hw', HERE / 'upstream', HERE / 'route3',
          HERE / 'experiments' / 'hunt_20261214', HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from route3.agent_expert_bc import make_agent

agent = make_agent(str(HERE / 'weights' / 'best.pt'))
