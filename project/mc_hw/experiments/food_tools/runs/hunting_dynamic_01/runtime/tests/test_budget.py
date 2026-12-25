"""Regression tests for decision and episode budgets."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from mc_rl.ppo import train_ppo
from mc_rl.vec_env import SubprocVecEnv

class ThresholdDisplayTest(unittest.TestCase):
    def test_dashboard_uses_course_threshold_without_overwriting_raw_flag(self):
        from mc_rl.render import _eval_card
        report={"episodes":[{"seed":11,"survival_steps":23979,"survived_day":False}],
                "median_survival_steps":23979,"survived_day_count":0}
        html=_eval_card(report,"test")
        self.assertIn("1/1",html)
        self.assertIn("≥23800",html)
        self.assertFalse(report["episodes"][0]["survived_day"])

class SamplingResetTest(unittest.TestCase):
    def test_stochastic_policy_restarts_random_sequence_on_new_environment(self):
        from mc_rl.agents import PolicyAgent
        from mc_rl.features import vector_size
        from mc_rl.macros import NUM_MACROS
        from mc_rl.mock_env import MockSurviveEnv
        from mc_rl.models import ActorCritic
        model = ActorCritic(vector_size(), NUM_MACROS, arch="mlp")
        agent = PolicyAgent(model, seed=7, deterministic=False)
        runs=[]
        for _ in range(2):
            env=MockSurviveEnv(seed=2, privileged=False, action_repeat=8)
            obs=env.reset()
            for _ in range(40):
                obs, _, _, _=env.step(agent(obs,env))
            runs.append(list(agent.macros))
        self.assertEqual(runs[0],runs[1])

class ValidationSplitTest(unittest.TestCase):
    def test_appending_dagger_samples_never_trains_on_old_validation(self):
        from mc_rl.imitation import split_demo_indices
        _, old_val = split_demo_indices(3000)
        for n in (4000, 5000, 10000):
            train, val = split_demo_indices(n)
            self.assertFalse(set(old_val).intersection(train))
            self.assertTrue(set(old_val).issubset(val))
            self.assertEqual(len(train) + len(val), n)

class BudgetTest(unittest.TestCase):
    def run_training(self, decisions, episodes=100, horizon=24000):
        vec = SubprocVecEnv(2, {"kind": "mock", "expert": True, "action_repeat": 8,
                                "mock_kwargs": {"max_episode_steps": horizon}})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                train_ppo(vec, {"total_ticks": decisions, "max_episodes": episodes,
                                "rollout_steps": 4, "epochs": 1, "minibatch": 4,
                                "arch": "mlp", "tasks": "survive_day", "replay_every": 0},
                          tmp, device="cpu", log_fn=lambda *_: None)
                return [json.loads(x) for x in (Path(tmp)/"metrics.jsonl").read_text().splitlines()]
        finally:
            vec.close()

    def test_decision_budget_has_exact_partial_rollout(self):
        rows = self.run_training(7)
        self.assertEqual(rows[-1]["decision_steps"], 7)
        self.assertGreater(rows[-1]["game_ticks"], 7)

    def test_episode_budget_does_not_overshoot_with_parallel_envs(self):
        rows = self.run_training(100, episodes=3, horizon=8)
        self.assertEqual(rows[-1]["episodes"], 3)
        self.assertEqual(rows[-1]["decision_steps"], 3)

if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
