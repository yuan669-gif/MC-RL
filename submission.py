"""Route-4 custom hybrid entry point.

The frozen route3 teacher provides high-level control and HomeShaft/HuntLine
behaviour; the learned component is the 24-map Opening BC selector.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE / 'project' / 'mc_hw', HERE / 'upstream', HERE / 'route3',
          HERE / 'experiments' / 'hunt_20261214', HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from route3.agent_expert_bc import make_agent


class _ContiguousAgent:
    """Normalize negative-stride POV views at the public submission boundary."""

    def __init__(self, inner):
        self._inner = inner
        self.pov_size = getattr(inner, 'pov_size', None)

    def __call__(self, observation, env):
        if 'pov' in observation:
            observation = dict(observation)
            observation['pov'] = np.ascontiguousarray(observation['pov'])
        return self._inner(observation, env)

    def __getattr__(self, name):
        return getattr(self._inner, name)


agent = _ContiguousAgent(make_agent(str(HERE / 'weights' / 'best.pt')))
