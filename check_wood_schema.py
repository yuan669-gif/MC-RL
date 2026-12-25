"""Regression check: legacy feature meanings stay invariant under v1.2 inventory."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
from benchmark_wood import FROZEN, ROOT, load_skill_agent, snapshot
from final_bc_wood import features as old
from final_bc_wood.tasks import TASK_INDEX

path = ROOT / 'experiments/wood_schema_fix_20261210/code/final_bc_wood/features.py'
spec = importlib.util.spec_from_file_location('candidate_features', path)
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)
sys.path.append('/home/nxz/mc_hw')
from mc_rl.mock_env import MockSurviveEnv
torch.set_num_threads(1)
agent = load_skill_agent(FROZEN / 'weights/best.pt')
env = MockSurviveEnv(seed=17, privileged=False)
obs = env.reset()
state = snapshot(obs)
new_items = old.INVENTORY_ITEMS
assert len(new_items) == 21 and fixed.vector_size() == 61
checks = 0
for task in ('wood', 'survive_day', 'craft'):
    for hand in ('air', 'wooden_sword', 'beef'):
        state.update(hand=hand, log=2, dirt=7, ticks=14000, home_rel=42, dist=9)
        for item in new_items[15:]:
            state[item] = 13
        drifted = old.vectorize(state, TASK_INDEX[task])
        old.INVENTORY_ITEMS = fixed.INVENTORY_ITEMS
        expected = old.vectorize(state, TASK_INDEX[task])
        old.INVENTORY_ITEMS = new_items
        actual = fixed.vectorize(state, TASK_INDEX[task])
        np.testing.assert_array_equal(actual, expected)
        assert len(drifted) == 67 and not np.array_equal(drifted[:61], actual)
        assert int(fixed.task_of_vectors(actual[None])[0]) == TASK_INDEX[task]
        checks += 1
env.close()
print('SCHEMA_REGRESSION_OK', checks, 'states; exact legacy vector equivalence; wood/survival task offsets verified')
