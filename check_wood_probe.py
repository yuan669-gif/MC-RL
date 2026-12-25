"""Verify diagnostic adapter matches the original wood branch and RNG consumption."""
import sys
import numpy as np
import torch
from benchmark_wood import FROZEN, WoodProbe, load_skill_agent, snapshot
sys.path.append('/home/nxz/mc_hw')
from mc_rl.mock_env import MockSurviveEnv

torch.set_num_threads(1)
original = load_skill_agent(FROZEN / 'weights/best.pt')
probe = load_skill_agent(FROZEN / 'weights/best.pt')
probe.__class__ = WoodProbe
probe.mode = 'sample'
probe.inputs = []
env = MockSurviveEnv(seed=789, action_repeat=1, privileged=False)
obs = env.reset()
checks = 0
for pitch in (-70, 0, 60, 85):
    for air in (300, 200):
        original.reset()
        probe.reset()
        state = snapshot(obs)
        state.update(pitch=pitch, air=air, log=0, food=20, life=20)
        original.mem.observe(state)
        probe.mem.observe(state)
        rng = torch.get_rng_state()
        expected = original.choose(obs, state)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = probe.choose(obs, state)
        assert actual == expected, (pitch, air, expected, actual)
        assert torch.equal(expected_rng, torch.get_rng_state())
        checks += 1
probe.mode = 'argmax'
probe.reset()
state = snapshot(obs)
state.update(log=0, air=300, food=20, life=20)
probe.mem.observe(state)
probe.choose(obs, state)
assert probe.probe['proposed'] == probe.probe['top1']
assert np.isclose(probe.inputs[-1][3].sum(), 1)
env.close()
print('WOOD_ADAPTER_OK', checks, 'sample equivalence cases; argmax and probabilities verified', flush=True)
