"""Frozen wood controller followed by the existing recipe and survival policies.

Use run_day_chain.py to select the code snapshot and serial execution guards.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from benchmark_wood import (AgentEnvView, BatchWoodProbe, ROOT, SkillChainAgent,
                            load_skill_agent, macro_turn_steps, make_env, plain_state,
                            pov_array, snapshot, write_json)
from final_bc_wood.features import EpisodeMemory, hand_type
from final_bc_wood.tasks import TaskTracker, get_task
from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal


def record(state):
    items = ('planks', 'stick', 'crafting_table', 'wooden_sword', 'wooden_pickaxe',
             'meat', 'coal', 'torch', 'light', 'sun')
    return dict(plain_state(state), hand=state['hand'], **{k: float(state[k]) for k in items})


class DayAgent(BatchWoodProbe):
    def reset(self):
        super().reset()
        self.dig_origin = None
        self.cover_tries = 0
        self.previous_seals = 0
        self.waiting_for_hand = 0

    def __call__(self, observation, env):
        if not self.queue:
            self.waiting_for_hand = 0
        action = super().__call__(observation, env)
        # A macro may keep sending attack for 48 ticks. Check every queued
        # tick, including while an equip request has not taken effect yet.
        if (self.pending in ('dig_down', 'chop') and action.get('attack')
                and hand_type(observation) == 'wooden_sword'):
            action['attack'] = 0
            if self.waiting_for_hand % 8 == 0:
                pick = self.prev_state['wooden_pickaxe'] >= 1
                action['equip'] = 'wooden_pickaxe' if pick and self.waiting_for_hand >= 8 else 'air'
            self.waiting_for_hand += 1
        else:
            self.waiting_for_hand = 0
        return action

    def guard_dig(self, state, action):
        # Only intervene after the survival policy itself has decided to dig.
        # Use the local entry height, not the (possibly distant) spawn height.
        if self.dig_origin is not None:
            x, y, z = self.dig_origin
            if math.hypot(state['x']-x, state['z']-z) > 1.5:
                self.dig_origin = None
        if self.dig_origin is None and action == 'dig_down':
            self.dig_origin = state['x'], state['y'], state['z']
            self.previous_seals = self.mem.sealed
            self.cover_tries = 0
        if self.dig_origin is None or state['air'] < 300 or self.mem.ticks < self.water_recovery_until:
            return action
        depth = self.dig_origin[1] - state['y']
        if depth < 2 or action in ('eat', 'equip_meat', 'equip_sword'):
            return action
        if self.mem.sealed > self.previous_seals and state['sky'] < .5:
            if state['damage_recent'] < .5 and action in ('dig_down', 'chop', 'seal_above', 'attack'):
                self.probe['dig_guard'] = 'preserve_cover'
                return 'sneak'
        elif depth >= 2.9 and state['dirt'] + state['cobblestone'] > 0 and self.cover_tries < 4:
            self.cover_tries += 1
            self.probe['dig_guard'] = 'cover_open_shaft'
            return 'seal_above'
        return action

    def choose(self, observation, state):
        if (self.phase == 'wood' and self.mem.ticks < self.wood_deadline
                and state['life'] >= 8 and state['log']*4 + state['planks'] < self._required_planks(state)):
            return super().choose(observation, state)
        if self.batch.active:
            self.batch.finish_episode(state)
        self.probe = dict(proposed=None, input_index=None)
        escape = self.avoid_lava(pov_array(observation), state)
        if escape:
            return escape
        action = SkillChainAgent.choose(self, observation, state)
        return self.guard_dig(state, action) if self.phase == 'survival' else action

    def _policy(self, model, observation, state, task, allowed=None):
        if task == 'wood':
            return super()._policy(model, observation, state, task, allowed)
        action = SkillChainAgent._policy(self, model, observation, state, task, allowed)
        self.probe['proposed'] = action
        return action

    def _emit(self, steps, repeat):
        if self.phase == 'wood':
            return super()._emit(steps, repeat)
        # Only shorten chops when harvesting. Keep normal recipe and dig durations.
        return SkillChainAgent._emit(self, macro_turn_steps(steps, self.pending), repeat)


def load_day_agent(checkpoint):
    agent = load_skill_agent(checkpoint)
    agent.__class__ = DayAgent
    agent.batch_cue = FrozenTrunkSignal(ROOT / CHECKPOINT_SOURCE)
    agent.single_pickup = agent.navigation = True
    agent.mode = 'argmax'
    agent.seed = 0
    agent.inputs = []
    return agent


class Observer:
    """Track the course milestones independently of the agent's queued clock."""
    def __init__(self, obs):
        self.mem = EpisodeMemory()
        self.mem.observe(snapshot(obs))
        self.last = snapshot(obs, self.mem)
        self.all_ticks = {}
        self.mining = dict(blocked=0, sword_hits=0, other_hits=0, air_requests=0, pick_requests=0)
        self.tasks = {}
        for name in ('wood', 'craft', 'tools', 'shelter', 'nightfall', 'survive_day', 'hunt', 'eat', 'torch'):
            tracker = TaskTracker(get_task(name))
            tracker.start(self.last, self.mem)
            self.tasks[name] = tracker

    def step(self, obs, macro, done, action=None):
        self.mem.ticks += 1
        state = snapshot(obs, self.mem)
        if action is not None and macro in ('chop', 'dig_down'):
            sword = self.last['hand'] == 'wooden_sword'
            hit = bool(action.get('attack'))
            self.mining['blocked'] += int(sword and not hit)
            self.mining['sword_hits'] += int(sword and hit)
            self.mining['other_hits'] += int(not sword and hit)
            self.mining['air_requests'] += int(action.get('equip') == 'air')
            self.mining['pick_requests'] += int(action.get('equip') == 'wooden_pickaxe')
        # Keep late completions separate from time-limited course milestones.
        for name, reached in (
            ('log1', state['log'] >= 1), ('log3', state['log'] >= 3),
            ('table', state['crafting_table'] >= 1),
            ('placed', macro == 'place_table' and state['crafting_table'] < self.last['crafting_table']),
            ('sword', state['wooden_sword'] >= 1), ('pickaxe', state['wooden_pickaxe'] >= 1),
            ('wield', state['hand'] == 'wooden_sword'),
            ('sword_lost', state['wooden_sword'] < self.last['wooden_sword'])):
            if reached:
                self.all_ticks.setdefault(name, self.mem.ticks)
        if macro == 'seal_above' and any(state[k] < self.last[k] for k in ('dirt', 'cobblestone')):
            self.mem.sealed += 1
        self.mem.observe(state)
        self.last = state
        for name, tracker in self.tasks.items():
            if self.mem.ticks <= tracker.task.horizon:
                _, events = tracker.update(state, macro, 1, final=done or self.mem.ticks == tracker.task.horizon)
                if events:
                    print('DAY_EVENT', self.mem.ticks, name, *events, flush=True)
        return state

    def marks(self):
        return {name: dict(t.done) for name, t in self.tasks.items()}


def run_day(seed, ticks, out: Path, checkpoint, stop_at_tools, require_tools=False):
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    agent = load_day_agent(checkpoint)
    frames, frame_ticks = [], []
    env = make_env(seed, action_repeat=1, strip_reward=True, resolution=(64, 64))
    try:
        obs = env.reset()
        assert set(obs) <= {'pov', 'inventory', 'equipped_items', 'life_stats', 'location_stats'}
        view = AgentEnvView(env)
        observer = Observer(obs)
        state = observer.last
        write_json(out / 'initial.json', dict(state=record(state)))
        with (out / 'trace.jsonl').open('w', buffering=1) as trace:
            for t in range(ticks):
                decision = not agent.queue
                action = agent(obs, view)
                if decision:
                    row = dict(agent.probe, tick=t, macro=agent.pending, phase=agent.phase,
                               scheduled_ticks=len(agent.queue)+1, state=record(state))
                    frames.append(obs['pov'].copy())
                    frame_ticks.append(t)
                obs, _, done, info = env.step(action)
                state = observer.step(obs, agent.pending, done, action)
                tools = observer.tasks['tools'].complete
                stop = done or t+1 == ticks or (stop_at_tools and tools)
                if require_tools and t+1 >= 6000 and not tools:
                    stop = True
                if not agent.queue or stop:
                    row.update(end_tick=t+1, end_state=record(state))
                    trace.write(json.dumps(row) + '\n')
                if (t+1) % 600 == 0 or stop:
                    progress = dict(seed=seed, ticks=t+1, phase=agent.phase, life=state['life'],
                                    food=state['food'], logs=state['log'], elapsed=round(time.time()-started, 1))
                    write_json(out / 'progress.json', dict(progress, milestones=observer.marks(),
                               mining=observer.mining, all_ticks=observer.all_ticks))
                    print('DAY_PROGRESS', json.dumps(progress), flush=True)
                if stop:
                    break
        frames.append(obs['pov'].copy())
        frame_ticks.append(t+1)
        np.savez_compressed(out/'frames.npz', frames=np.stack(frames), ticks=frame_ticks)
        result = dict(progress, done=bool(done), survived_day=bool(info['survived_day']),
                      survival_steps=int(info['survival_steps']), tools_complete=tools,
                      milestones=observer.marks(), final_state=record(state),
                      mining=observer.mining, all_ticks=observer.all_ticks,
                      transitions=agent.phase_history, diagnostic_only=True)
        write_json(out/'result.json', result)
        print('DAY_RESULT', seed, result['survival_steps'], result['survived_day'], tools, flush=True)
    except BaseException as exc:
        write_json(out/'failure.json', dict(error=repr(exc)))
        raise
    finally:
        env.close()
