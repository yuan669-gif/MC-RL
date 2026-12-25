"""Smoke-check the handed-off submission against pristine upstream interfaces.

Run with the project's Linux Python 3.8 environment. Default is mock only;
--real explicitly starts one short Minecraft session, never full evaluation.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--upstream', type=Path, required=True)
parser.add_argument('--submission', type=Path, required=True)
parser.add_argument('--real', action='store_true')
args = parser.parse_args()
sys.path.insert(0, str(args.upstream.resolve()))
entry = args.submission.resolve() / 'submission.py'
spec = importlib.util.spec_from_file_location('submission', entry)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
agent = module.agent
assert callable(agent)
from survive_day.eval import AgentEnvView, agent_pov_size
from mc_rl.mock_env import MockSurviveEnv

print('CHECKPOINT_SHA256', hashlib.sha256((entry.parent/'weights/best.pt').read_bytes()).hexdigest(), flush=True)
print('POV_SIZE', agent_pov_size(agent), flush=True)
for seed in (11, 23):
    env = MockSurviveEnv(seed=seed, action_repeat=1, privileged=False)
    view = AgentEnvView(env)
    obs = env.reset()
    try:
        for step in range(32):
            action = agent(obs, view)
            assert isinstance(action, dict)
            assert set(action) == set(env.action_space.no_op())
            assert agent._env is view
            obs, _, done, info = env.step(action)
            if done:
                break
        print('MOCK_INTERFACE_OK', seed, 'decisions', agent.mem.decisions, flush=True)
    finally:
        env.close()

if args.real:
    from survive_day import make_env
    env = make_env(11, action_repeat=1, strip_reward=True)
    try:
        obs = env.reset()
        print('REAL_ENV_RESET_OK', sorted(obs), flush=True)
        view = AgentEnvView(env)
        for step in range(8):
            action = agent(obs, view)
            assert env.action_space.contains(action), repr(action)
            obs, _, done, info = env.step(action)
            if done:
                break
        print('REAL_SUBMISSION_STEPS_OK', step + 1, flush=True)
    finally:
        env.close()
