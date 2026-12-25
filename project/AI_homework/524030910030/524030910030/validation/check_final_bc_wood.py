"""Submission entry smoke and integrity checks; no Minecraft launch."""
from pathlib import Path
import sys,hashlib,json,importlib.util
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/home/nxz/mc_hw')
# The official package may already be loaded by the evaluator.
import mc_rl.tasks
from survive_day.survive_specs import SurviveDayEnvSpec
from unittest.mock import patch
with patch.object(SurviveDayEnvSpec,'make',side_effect=AssertionError('entry must not launch Minecraft')):
 spec=importlib.util.spec_from_file_location('selected_submission',ROOT/'submission.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
agent=module.agent
assert agent.__class__.__module__=='final_bc_wood.skill_chain'
assert agent.learned_wood_only and agent.food_model is None
checkpoint=torch.load(ROOT/'weights/best.pt',map_location='cpu')
for name in ('wood','survival'):
 actual=getattr(agent,name+'_model').state_dict();expected=checkpoint[name+'_state_dict']
 assert set(actual)==set(expected)
 assert all(torch.equal(actual[k],expected[k]) for k in actual)
from final_bc_wood.mock_env import MockSurviveEnv
steps=0
for repeat in (1,8):
 env=MockSurviveEnv(seed=17,action_repeat=repeat,privileged=False);obs=env.reset()
 for _ in range(40):
  action=agent(obs,env);assert isinstance(action,dict)
  obs,_,done,info=env.step(action);steps+=1
  if done:break
 env.close()
manifest=json.loads((ROOT/'results/final_bc_wood/manifest.json').read_text())
assert hashlib.sha256((ROOT/'weights/best.pt').read_bytes()).hexdigest()==manifest['checkpoint_sha256']
print(json.dumps(dict(passed=True,mock_steps=steps,action_repeats=[1,8],isolated_package=True,wood_and_survival_weights_exact=True,import_did_not_launch_minecraft=True,checkpoint_sha256=manifest['checkpoint_sha256'])))
