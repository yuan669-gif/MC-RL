"""官方口径评测：未改动的 survive_day.make_env(strip_reward=True)，10 个固定种子并行。

输出字段和 survive_day.evaluate 相同（seed / survival_steps / survived_day / life / food），
额外加 death_cause、宏动作直方图，以及可选的回放（给 HTML 用）。
"""

import json
import hashlib
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from survive_day.constants import EVAL_SEEDS


def _make_agent(kind, checkpoint, task, seed, device):
    from mc_rl.agents import DaytimeScript, PolicyAgent, RandomMacroAgent

    if kind == "policy":
        from mc_rl.models import load_checkpoint

        model, extra = load_checkpoint(checkpoint, device)
        return PolicyAgent(model, task=task, device=device, seed=extra.get("policy_seed", 0),
                           deterministic=extra.get("evaluation_deterministic", True))
    if kind == "random_macro":
        return RandomMacroAgent(task=task, seed=seed)
    if kind == "daytime":
        return DaytimeScript(task=task)
    if kind == "noop":
        return None
    raise ValueError(kind)


def run_eval_episode(args):
    kind, checkpoint, task, seed, action_repeat, record, out_dir, env_kind, env_vars = args
    os.environ.update(env_vars or {})
    from mc_rl.features import EpisodeMemory, pov_array, snapshot
    from mc_rl.tasks import classify_death, TaskTracker, TASKS

    if env_kind == "mock":
        from mc_rl.mock_env import MockSurviveEnv

        env = MockSurviveEnv(seed=seed, action_repeat=action_repeat, privileged=False)
    else:
        from survive_day import make_env

        env = make_env(seed, action_repeat=action_repeat, strip_reward=True)
    agent = _make_agent(kind, checkpoint, task, seed, "cpu")
    history, frames, trace = [], [], []
    mem = EpisodeMemory()
    info = {"survival_steps": 0, "survived_day": False, "life": None, "food": None}
    start = time.time()
    try:
        observation = env.reset()
        mem.observe(snapshot(observation))
        trackers = {t.name: TaskTracker(t) for t in TASKS}
        for tracker in trackers.values():
            tracker.start(snapshot(observation, mem), mem)
        history.append(snapshot(observation, mem))
        done = False
        step = 0
        last_decision = None
        while not done:
            action = env.action_space.no_op() if agent is None else agent(observation, env)
            observation, _reward, done, info = env.step(action)
            step += 1
            mem.ticks = int(info["survival_steps"])
            if agent is not None:
                for key in ("table_pos", "furnace_pos", "sealed"):
                    setattr(mem, key, getattr(agent.mem, key))
            state = snapshot(observation, mem)
            mem.observe(state)
            macro = agent.pending if agent is not None else "noop"
            newly = []
            for name, tracker in trackers.items():
                _diagnostic_reward, events = tracker.update(state, macro, action_repeat, final=done)
                if name == task:
                    newly = events
            # Death classification expects decision snapshots, independent of API action_repeat.
            decision = agent.mem.decisions if agent is not None else int(info["survival_steps"]) // 8
            if decision != last_decision or done:
                history.append(state)
                history = history[-8:]
                last_decision = decision
            if record and (step % 2 == 0 or done):
                frames.append(pov_array(observation).copy())
                entry = {k: state.get(k) for k in ("life", "food", "sun", "dy", "ticks", "log", "planks",
                                                   "stick", "crafting_table", "dirt", "meat", "hand", "pitch")}
                entry.update(macro=agent.pending if agent is not None else "noop", reward=0.0, newly=newly, score=trackers[task].score)
                trace.append(entry)
    finally:
        env.close()
    died = not info.get("survived_day") and not info.get("alive", True)
    result = {
        "seed": int(seed),
        "policy_deterministic": getattr(agent, "deterministic", None),
        "survival_steps": int(info["survival_steps"]),
        "survived_day": bool(info["survived_day"]),
        "life": None if info.get("life") is None else float(np.asarray(info["life"]).reshape(-1)[0]),
        "food": None if info.get("food") is None else float(np.asarray(info["food"]).reshape(-1)[0]),
        "death_cause": classify_death(history) if died else None,
        "macro_hist": dict(Counter(getattr(agent, "macros", []))) if agent is not None else {},
        "wall_seconds": round(time.time() - start, 1),
        "skill_diagnostics": {name: tracker.summary() for name, tracker in trackers.items()},
    }
    if record and frames and out_dir:
        from mc_rl.render import save_replay

        episode = {**trackers[task].summary(), "task": task, "score": trackers[task].score,
                   "success": result["survival_steps"] >= 23800,
                   "survival_steps": result["survival_steps"], "died": died,
                   "death_cause": result["death_cause"]}
        save_replay(out_dir, f"eval_{kind}_seed{seed}", {"frames": np.stack(frames), "trace": trace,
                                                         "episode": episode, "seed": seed})
    return result


def evaluate_parallel(kind, checkpoint=None, seeds=EVAL_SEEDS, task="survive_day", action_repeat=8,
                      workers=10, record=False, out_dir=None, env_kind="minerl", env_vars=None):
    from survive_day.scoring import check_seeds, summarize

    seeds = tuple(seeds)
    if env_kind != "mock":
        check_seeds(seeds)
    jobs = [(kind, checkpoint, task, s, action_repeat, record, out_dir, env_kind, env_vars) for s in seeds]
    ctx = mp.get_context("spawn")
    fingerprint = "baseline"
    checkpoint_sha256 = None
    if checkpoint and kind == "policy":
        with open(checkpoint, "rb") as handle:
            checkpoint_sha256 = hashlib.sha256(handle.read()).hexdigest()
            fingerprint = checkpoint_sha256[:12]
    partial = None
    episodes = []
    try:
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            partial = open(os.path.join(out_dir, f"partial_{kind}_{fingerprint}.jsonl"), "w", encoding="utf-8")
        with ctx.Pool(min(workers, len(jobs))) as pool:
            for episode in pool.imap_unordered(run_eval_episode, jobs):
                episodes.append(episode)
                if partial:
                    partial.write(json.dumps({"environment": env_kind, "agent": kind, **episode}, ensure_ascii=False) + "\n")
                    partial.flush()
                print(f"[eval {kind}] {len(episodes)}/{len(jobs)} seed={episode['seed']} "
                      f"survival={episode['survival_steps']} threshold_pass={episode['survival_steps'] >= 23800}", flush=True)
    finally:
        if partial:
            partial.close()
    order = {int(seed): index for index, seed in enumerate(seeds)}
    episodes.sort(key=lambda episode: order[episode["seed"]])
    report = summarize(episodes)
    causes = Counter(e["death_cause"] for e in episodes if e["death_cause"])
    report["death_causes"] = dict(causes)
    report["environment"] = env_kind
    report["evaluation_valid_for_submission"] = env_kind == "minerl"
    report["survival_threshold"] = 23800
    report["survived_threshold_count"] = sum(e["survival_steps"] >= 23800 for e in episodes)
    report["policy_deterministic"] = episodes[0].get("policy_deterministic")
    report["agent"] = kind
    report["checkpoint"] = checkpoint
    report["checkpoint_sha256"] = checkpoint_sha256
    report["action_repeat"] = action_repeat
    return report


def write_report(report, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
