"""Bounded natural-spawn wood diagnostics. No training or submission mutation.

Uses the official v1.2 environment, standard observations and action_repeat=1.
Only the deployed learned-wood branch and its existing safety layer are active.
Recipes and phase transitions are excluded so logs cannot be consumed.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path('/mnt/d/2027-1/AI/Assignment2')
FROZEN = Path('/home/nxz/mc_work/submission_frozen_20261209')
sys.path.insert(0, '/home/nxz/mc_upstream')
CODE = Path(sys.argv[sys.argv.index('--code-dir') + 1]) if '--code-dir' in sys.argv else FROZEN / 'code'
sys.path.insert(0, str(CODE))
from survive_day import make_env
from survive_day.eval import AgentEnvView
from final_bc_wood.agents import TRAIN_REPEAT
from final_bc_wood.skill_chain import SkillChainAgent, load_skill_agent
from final_bc_wood.features import snapshot, vectorize, pov_array
from final_bc_wood.macros import MACROS, action_mask
from final_bc_wood.models import to_tensors
from final_bc_wood.tasks import TASK_INDEX
from wood_batch_controller import ASSUMED_STANDOFF, BIG_YAW, CUT_ORDER, WoodBatch, macro_turn_steps, xyz
from wood_shore_escape import ShoreEscape
from wood_exploration import Exploration
from wood_foliage import gray_trunk, leaf_screen, leaf_center, savanna_crown, landed_oak
from wood_single_controller import NEAR_TRUNK_WIDTH, SingleWood

ALLOWED = {'forward', 'forward_jump', 'back', 'turn_left', 'turn_right',
           'turn_left_big', 'turn_right_big', 'look_up', 'look_down',
           'look_level', 'chop', 'attack'}
SEARCH_ACTIONS = ('forward', 'forward_jump', 'back', 'turn_left', 'turn_right', 'turn_left_big', 'turn_right_big')
FIELDS = ('life', 'food', 'air', 'x', 'y', 'z', 'yaw', 'pitch', 'log', 'dirt',
          'cobblestone', 'sky', 'dy')


def plain_state(state):
    return {k: float(state[k]) for k in FIELDS if k in state}


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


class WoodProbe(SkillChainAgent):
    def _policy(self, model, observation, state, task, allowed=None):
        mask = action_mask(state)
        if allowed is not None:
            mask &= np.array([n in allowed for n in MACROS])
        assert mask.any()
        vec = vectorize(state, TASK_INDEX[task])
        frame = pov_array(observation)
        batch = to_tensors({'vec': vec[None], 'pov': frame[None], 'mask': mask[None]}, 'cpu')
        with torch.no_grad():
            logits, _ = model(batch)
            dist = Categorical(logits=logits)
            a = logits.argmax(-1) if self.mode == 'argmax' else dist.sample()
        probs = dist.probs[0].numpy()
        top = int(probs.argmax())
        self.probe.update(proposed=MACROS[int(a[0])], top1=MACROS[top],
                          top1_probability=float(probs[top]), entropy=float(dist.entropy()[0]))
        self.inputs.append((vec.copy(), frame.copy(), mask.copy(), probs.copy()))
        self.probe['input_index'] = len(self.inputs) - 1
        return MACROS[int(a[0])]

    def choose(self, observation, state):
        self.probe = {'state': plain_state(state), 'proposed': None, 'input_index': None}
        self._observe_safety(state)
        gain = max(0, state['log'] - self.last_log)
        self.collected_logs += gain
        if gain:
            self.last_gain_tick = self.mem.ticks
            self.chop_without_gain = 0
        self.last_log = state['log']
        if getattr(self, 'shore', None) is not None:
            escape = self.shore.choose(pov_array(observation), state)
            if escape is not None:
                self.probe['water_recovery'] = escape[0]
                self.probe['bank_heading'] = self.shore.heading
                return escape[1]
        if state['air'] < 290 or self.mem.ticks < self.water_recovery_until:
            return self._recover_water(state)
        self.wood_decisions += 1
        if hasattr(self, '_learned_wood_action'):
            chosen = self._learned_wood_action(observation, state)
            self.probe['feedback_reason'] = self.wood_feedback.reason
            self.probe['feedback_recoveries'] = self.wood_feedback.recoveries
            return chosen
        action = self._policy(self.wood_model, observation, state, 'wood', ALLOWED)
        return self._movement_safety(action, observation, state)


class BatchWoodProbe(WoodProbe):
    """Opt-in variant; the original benchmark and teacher macros are unchanged."""

    single_pickup = False
    navigation = False

    def reset(self):
        super().reset()
        controller = SingleWood if self.single_pickup else WoodBatch
        self.batch = controller(lambda frame: self.batch_cue.confirm(frame)['confirmed'])
        if self.navigation:
            self.batch.corner_pickup = True
        self.landing = None
        self.recheck_bark = None
        self.approach_steps = 0
        self.approach_origin = None
        self.search_pose = None
        self.search_stalls = 0
        self.search_turns = 0
        self.search_recoveries = 0
        self.search_exit = []
        self.shore = ShoreEscape() if self.navigation else None
        self.exploration = Exploration() if self.navigation else None
        self.blocked_sites = []
        self.crown_yaw = None
        self.crown_until = 0
        self.next_leaf_clear = 0
        self.last_leaf_vote = -100
        self.root_until = 0

    def _inspect_root(self, observation, frame, state, target):
        """Keep the original yaw while opening an eye-level and lower sightline."""
        self.probe['root_scan'] = True
        if target and abs(target['x'] - 31.5) < 11 and target['width'] >= 6:
            self.root_until = 0
            return None
        pitch = state['pitch']
        if leaf_center(frame) and self.root_hits < 3:
            self.root_hits += 1
            return 'chop'
        self.root_hits = 0
        if pitch < 25:
            return 'look_down'
        if self.root_moves < 2 and self._movement_safety('forward', observation, state) == 'forward':
            self.root_moves += 1
            return 'forward'
        if pitch < 55:
            return 'look_down'
        self.root_until = 0
        return 'look_level'

    def _seek_canopy(self, frame, observation, state, proposal):
        """Hold one heading across brief occlusions and competing tree crowns."""
        if self.mem.ticks >= self.crown_until:
            self.crown_yaw = None
        offset = 0.
        if self.crown_yaw is not None:
            offset = (self.crown_yaw - state['yaw'] + 180) % 360 - 180
        expected_x = 31.5 + 18 * math.tan(math.radians(offset))
        crown = self.batch_cue.canopy_x(frame, expected_x)
        if self.navigation and crown is None:
            crown = savanna_crown(frame, expected_x)
            if crown is not None:
                self.probe['savanna_x'] = crown
        if crown is not None:
            angle = math.degrees(math.atan((crown - 31.5) / 18))
            if self.crown_yaw is None or abs(angle - offset) < 22:
                self.crown_yaw = state['yaw'] + angle
                self.crown_until = self.mem.ticks + 48
                self.probe['canopy_x'] = crown
                offset = angle
        if self.crown_yaw is None:
            return None
        self.probe['first_target_action'] = 'seek_canopy'
        self.probe['canopy_yaw'] = self.crown_yaw
        if abs(offset) > 32:
            return 'turn_right_big' if offset > 0 else 'turn_left_big'
        if abs(offset) > 12:
            return 'turn_right' if offset > 0 else 'turn_left'
        if proposal in ('forward', 'forward_jump'):
            return proposal
        return self._movement_safety('forward', observation, state)

    def _recover_search_stall(self, observation, state):
        """Use horizontal displacement so jumping in place cannot count as progress."""
        position = (state['x'], state['z'])
        previous = self.search_pose
        self.search_pose = position
        if previous is not None:
            moved = math.dist(previous, position)
            if moved >= .20:
                self.search_stalls = self.search_turns = 0
            if self.pending in ('forward', 'forward_jump', 'back', 'tree_step'):
                minimum = .025 if self.pending == 'tree_step' else .12
                self.search_stalls = self.search_stalls + 1 if moved < minimum else 0
            elif self.pending and self.pending.startswith(('turn_', 'aim_', 'look_')):
                self.search_turns = self.search_turns + 1 if moved < .20 else 0

        if not self.search_exit and (self.search_stalls >= 3 or self.search_turns >= 7):
            blocked = self.search_stalls >= 3
            turn = 'turn_left_big' if self.search_recoveries % 2 == 0 else 'turn_right_big'
            self.search_recoveries += 1
            self.search_stalls = self.search_turns = 0
            self.approach_steps = 0
            self.approach_origin = None
            self.search_exit = ['back'] if blocked else []
            if abs(state['pitch']) > 8:
                self.search_exit.append('look_level')
            self.search_exit.extend([turn] * (2 if self.search_recoveries % 3 else 3))
            self.search_exit.extend(['forward_jump', 'forward'])
            if self.navigation and blocked:
                # A second stall near the same bank: try climbing straight through
                # successive one-block steps before retreating and circling again.
                if any(math.dist(position, old) < 5 for old in self.blocked_sites):
                    self.search_exit = ['forward_jump'] * 4
                    self.blocked_sites.clear()
                else:
                    self.blocked_sites = (self.blocked_sites + [position])[-6:]

        if self.search_exit:
            self.probe['first_target_action'] = 'search_stall_escape'
            self.probe['search_recoveries'] = self.search_recoveries
            self.search_stalls = self.search_turns = self.safety_move_stalls = 0
            return self._movement_safety(self.search_exit.pop(0), observation, state)
        return None

    def _emit(self, steps, repeat):
        planned_steps = len(steps)
        steps = self.batch.motion_steps(steps, self.pending)
        if len(steps) < planned_steps:
            self.mem.ticks -= TRAIN_REPEAT * (planned_steps - len(steps))
        if (self.single_pickup and self.pending == 'tree_step' and self.probe.get('first_target_action') == 'approach'
                and self.probe['first_target']['width'] >= 10):
            steps = [dict(step, sneak=1) for step in steps]
        if self.probe.get('water_recovery'):
            steps = [dict(step, jump=1) for step in steps]
        return super()._emit(macro_turn_steps(steps, self.pending), repeat)

    def _search_without_target(self, observation, state, reason):
        probabilities = self.inputs[self.probe['input_index']][3]
        choices = SEARCH_ACTIONS
        # After a tree disappears during an aim adjustment, do not immediately
        # undo that turn on the same uncertain view.
        if self.pending in ('aim_left', 'turn_left', 'turn_left_big'):
            choices = tuple(name for name in choices if not name.startswith('turn_right'))
        elif self.pending in ('aim_right', 'turn_right', 'turn_right_big'):
            choices = tuple(name for name in choices if not name.startswith('turn_left'))
        options = probabilities[[MACROS.index(name) for name in choices]]
        if options.sum() == 0:
            action = next(name for name in choices if name.endswith('_big'))
        elif self.mode == 'argmax':
            action = choices[int(options.argmax())]
        else:
            action = choices[int(Categorical(probs=torch.as_tensor(options)).sample())]
        self.probe['first_target_action'] = reason
        return self._movement_safety(action, observation, state)

    def avoid_lava(self, frame, state):
        if not self.navigation:
            return None
        details = {}
        command = self.exploration.hazard(frame, state, self.mem.ticks, details)
        if command:
            self.probe = dict(state=plain_state(state), proposed=None, input_index=None, **details)
            if self.batch.active:
                self.batch._finish('lava_retreat', state)
            self.search_exit.clear()
            self.search_pose = self.crown_yaw = self.approach_origin = None
            self.approach_steps = self.root_until = 0
            self.landing = self.recheck_bark = None
        return command

    def choose(self, observation, state):
        frame = pov_array(observation)
        escape = self.avoid_lava(frame, state)
        if escape:
            return escape
        if self.batch.active:
            self.search_pose = None
            self.probe = dict(state=plain_state(state), proposed=None, input_index=None, batch_phase=self.batch.phase)
            self._observe_safety(state)
            command = self.batch.choose(frame, state)
            if command == 'tree_step':
                self.probe['pickup_motion'] = self.batch.pickup_key
            walking = command == 'forward' or (self.single_pickup and command in ('tree_step', 'forward_jump'))
            if walking and self._movement_safety('forward', observation, state) != 'forward':
                return self.batch._finish('pickup_movement_unsafe', state)
            return command
        proposal = super().choose(observation, state)
        if self.probe.get('water_recovery'):
            self.search_stalls = self.search_turns = self.safety_move_stalls = 0
            self.approach_steps = 0
            self.approach_origin = self.crown_yaw = None
        if (self.probe.get('water_recovery') or state['life'] < 8 or state['air'] < 290
                or self.mem.ticks < self.water_recovery_until):
            if self.navigation:
                self.exploration.reset_route()
            self.search_pose = None
            self.search_exit.clear()
            self.root_until = 0
            self.landing = None
            self.recheck_bark = None
            return proposal
        if self.landing is not None:
            height, pitch, size, color = self.landing
            self.landing = None
            drop = height - state['y']
            if .2 < drop < 1.5:
                # Restore the line of sight from the ground, then run RGB detection again.
                state['_tree_target_pitch'] = max(-75., pitch - math.degrees(math.atan2(drop, .40)))
                self.recheck_bark = (size, color)
                self.probe['first_target_action'] = 'reaim_after_landing'
                return 'tree_aim'
        if self.single_pickup and self.mem.ticks >= self.root_until:
            recovery = self._recover_search_stall(observation, state)
            if recovery is not None:
                if self.navigation:
                    self.exploration.reject_heading(state, self.mem.ticks)
                self.crown_yaw = None
                return recovery
        target = self.batch_cue.first_target(frame, close_range=self.single_pickup)
        if self.navigation:
            gray = gray_trunk(frame)
            if gray is not None and (target is None or gray['width'] > target['width']):
                target = gray
            if self.recheck_bark is not None:
                size, color = self.recheck_bark
                self.recheck_bark = None
                if color is not None and landed_oak(frame, color):
                    target = dict(x=31.5, y=31.5, width=size, height=8, cue='landed_oak')
                elif target is None or abs(target['x']-31.5) > 5:
                    self.probe['first_target_action'] = 'landing_target_lost'
                    return 'look_level'
            if self.mem.ticks < self.root_until:
                command = self._inspect_root(observation, frame, state, target)
                if command:
                    self.probe['first_target_action'] = 'inspect_root'
                    return command
            if (target is None and proposal == 'chop' and abs(state['pitch']) <= 12
                    and self.mem.ticks >= self.next_leaf_clear and leaf_screen(frame)):
                if self.mem.ticks - self.last_leaf_vote <= 32:
                    self.root_until = self.mem.ticks + 144
                    self.root_hits, self.root_moves = 1, 0
                    self.next_leaf_clear = self.root_until + 48
                    self.search_pose = self.crown_yaw = self.approach_origin = None
                    self.search_stalls = self.search_turns = self.approach_steps = 0
                    self.probe['first_target_action'] = 'clear_leaf_screen'
                    return 'chop'
                self.last_leaf_vote = self.mem.ticks
        self.probe['first_target'] = target
        if self.navigation:
            if target is not None:
                self.exploration.reset_route()
                self.exploration.next_scan = max(self.exploration.next_scan, self.mem.ticks + 80)
            else:
                step = self.exploration.search(frame, state, self.mem.ticks, self.last_gain_tick, self.probe)
                if step:
                    self.crown_yaw = self.approach_origin = None
                    self.approach_steps = self.search_turns = 0
                    return self._movement_safety(step, observation, state)
        if self.single_pickup and abs(state['pitch']) <= 12:
            # A small patch below the horizon often belongs to the grass bank.
            low_patch = target is not None and target['width'] <= 4 and target['y'] >= 39
            if target is None or low_patch:
                if (target is None and self.search_stalls and self.pending in ('forward', 'forward_jump')
                        and self.mem.ticks >= self.next_leaf_clear and self.batch_cue.leaves_block_view(frame)):
                    self.next_leaf_clear = self.mem.ticks + 48
                    self.probe['first_target_action'] = 'clear_blocking_leaves'
                    return 'chop'
                steering = self._seek_canopy(frame, observation, state, proposal)
                if steering is not None:
                    self.approach_steps = 0
                    self.approach_origin = None
                    return steering
            else:
                self.crown_yaw = None
        if target is None:
            self.approach_steps = 0
            self.approach_origin = None
            if proposal == 'look_level' and abs(state['pitch']) <= .75 and self.probe['input_index'] is not None:
                return self._search_without_target(observation, state, 'search_instead_of_level_noop')
            if proposal in ('chop', 'attack') and self.probe['input_index'] is not None:
                return self._search_without_target(observation, state, 'search_instead_of_blind_attack')
            return proposal

        horizontal = target['x'] - 31.5
        vertical = target['y'] - 31.5
        if abs(horizontal) > 1.5:
            self.probe['first_target_action'] = 'center_yaw'
            if abs(horizontal) >= 6:
                return 'turn_right' if horizontal > 0 else 'turn_left'
            return 'aim_right' if horizontal > 0 else 'aim_left'
        if abs(vertical) > max(2., .18 * target['height']):
            self.probe['first_target_action'] = 'center_pitch'
            return 'aim_down' if vertical > 0 else 'aim_up'
        if self.approach_origin is None:
            self.approach_origin = xyz(state)
        travel = float(np.linalg.norm(np.subtract(xyz(state), self.approach_origin)))
        approach_width = NEAR_TRUNK_WIDTH if self.single_pickup else 5
        step_budget = 48 if self.single_pickup else 24
        travel_budget = 4.5 if self.single_pickup else 2.8
        if target['width'] < approach_width and self.approach_steps < step_budget and travel < travel_budget:
            safety = self._movement_safety('forward', observation, state)
            if safety != 'forward':
                self.approach_steps = 0
                self.approach_origin = None
                return safety
            self.approach_steps += 1
            self.probe['first_target_action'] = 'approach'
            return 'tree_step'
        if self.pending == 'tree_step':
            self.probe['first_target_action'] = 'settle_after_approach'
            return 'noop'
        if target['width'] >= (NEAR_TRUNK_WIDTH if self.single_pickup else 4):
            if (self.navigation and self.pending == 'forward_jump'
                    and abs(state['y'] - round(state['y'])) > .05):
                color = (np.median(frame[28:36, 28:36], axis=(0, 1))
                         if target.get('cue') == 'oak_face' else None)
                self.landing = (state['y'], state['pitch'], target['width'], color)
                self.search_pose = None
                self.search_turns = self.search_stalls = 0
                self.probe['first_target_action'] = 'wait_for_landing'
                return 'noop'
            standoff = 14. / target['width'] if self.single_pickup else target.get('standoff', ASSUMED_STANDOFF)
            command = self.batch.start(frame, state, standoff=standoff)
            if command is not None:
                self.approach_steps = 0
                self.approach_origin = None
                self.probe['batch_phase'] = 'start'
                self.probe['first_target_action'] = 'cut_centered_trunk'
                return command
        self.approach_steps = 0
        self.approach_origin = None
        return 'turn_right'


def run_episode(seed, mode, ticks, out, policy_seed=0, checkpoint=None, batch_three=False, env=None, single_pickup=False, navigation=False):
    if navigation and not single_pickup:
        raise ValueError("Navigation requires single pickup.")
    if batch_three and single_pickup:
        raise ValueError('Choose one harvesting controller.')
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    agent = load_skill_agent(checkpoint or FROZEN / 'weights/best.pt')
    assert agent.learned_wood_only and agent.food_model is None
    controlled_harvest = batch_three or single_pickup
    agent.__class__ = BatchWoodProbe if controlled_harvest else WoodProbe
    if controlled_harvest:
        from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal
        agent.batch_cue = FrozenTrunkSignal(ROOT / CHECKPOINT_SOURCE)
        agent.single_pickup = single_pickup
        agent.navigation = navigation
    agent.mode = mode
    agent.seed = policy_seed
    agent.inputs = []
    if env is None:
        env = make_env(seed, action_repeat=1, strip_reward=True, resolution=(64, 64))
    records, frames, frame_ticks = [], [], []
    dwell = Counter()
    first_log = third_log = None
    done = False
    last_macro = None
    max_no_log_swing_ticks = swing_ticks = 0
    initial = None
    try:
        obs = env.reset()
        if controlled_harvest:
            assert set(obs).issubset({'pov', 'inventory', 'equipped_items', 'life_stats', 'location_stats'})
        view = AgentEnvView(env)
        initial = dict(state=plain_state(snapshot(obs)),
                       pov_sha256=hashlib.sha256(obs['pov'].tobytes()).hexdigest())
        write_json(out / 'initial.json', initial)
        with (out / 'trace.jsonl').open('w', buffering=1) as trace:
            for t in range(ticks):
                decision = not agent.queue
                action = agent(obs, view)
                if decision:
                    if records:
                        records[-1]['end_tick'] = t
                        records[-1]['end_state'] = plain_state(snapshot(obs, agent.mem))
                        trace.write(json.dumps(records[-1]) + '\n')
                    row = dict(agent.probe, tick=t, macro=agent.pending,
                               scheduled_ticks=len(agent.queue) + 1)
                    records.append(row)
                    frames.append(obs['pov'].copy())
                    frame_ticks.append(t)
                prev_log = snapshot(obs, agent.mem)['log']
                obs, _, done, _ = env.step(action)
                state = snapshot(obs, agent.mem)
                dwell[agent.pending] += 1
                if state['log'] >= 1 and first_log is None:
                    first_log = t + 1
                if state['log'] >= 3 and third_log is None:
                    third_log = t + 1
                if state['log'] > prev_log:
                    swing_ticks = 0
                elif agent.pending in ('chop', 'attack'):
                    swing_ticks = swing_ticks + 1 if last_macro in ('chop', 'attack') else 1
                else:
                    swing_ticks = 0
                max_no_log_swing_ticks = max(max_no_log_swing_ticks, swing_ticks)
                last_macro = agent.pending
                if (t + 1) % 600 == 0:
                    progress = dict(seed=seed, mode=mode, ticks=t + 1, logs=state['log'],
                                    life=state['life'], elapsed=time.time() - started)
                    write_json(out / 'progress.json', progress)
                    print('WOOD_PROGRESS', json.dumps(progress), flush=True)
                if done or third_log is not None:
                    break
            if records:
                records[-1]['end_tick'] = t + 1
                records[-1]['end_state'] = plain_state(state)
                trace.write(json.dumps(records[-1]) + '\n')
        frames.append(obs['pov'].copy())
        frame_ticks.append(t + 1)
        np.savez_compressed(out / 'frames.npz', frames=np.stack(frames), ticks=frame_ticks)
        if agent.inputs:
            np.savez_compressed(out / 'inputs.npz',
                                **{key: np.stack([x[i] for x in agent.inputs])
                                   for i, key in enumerate(('vec', 'pov', 'mask', 'probs'))})
        result = dict(seed=seed, mode=mode, policy_seed=policy_seed, budget_ticks=ticks,
                      ticks=t + 1, done=done, success=third_log is not None,
                      first_log_tick=first_log, third_log_tick=third_log,
                      final_state=plain_state(state), decisions=len(records),
                      action_ticks=dict(dwell), action_decisions=dict(Counter(r['macro'] for r in records)),
                      max_consecutive_swing_ticks_without_log=max_no_log_swing_ticks,
                      initial=initial, elapsed=time.time() - started)
        if controlled_harvest:
            agent.batch.finish_episode(state)
        if batch_three:
            result.update(big_yaw=BIG_YAW, cut_order=CUT_ORDER, batch_attempts=agent.batch.attempts)
        if single_pickup:
            result.update(big_yaw=BIG_YAW, navigation=navigation, harvest='one_log_at_a_time', single_attempts=agent.batch.attempts)
        write_json(out / 'result.json', result)
        print('WOOD_RESULT', json.dumps(result), flush=True)
        return result
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc), elapsed=time.time() - started))
        raise
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code-dir', type=Path, default=CODE)
    p.add_argument('--checkpoint', type=Path, default=FROZEN / 'weights/best.pt')
    p.add_argument('--seeds', nargs='+', type=int, default=[32011, 32023, 32047, 32083])
    p.add_argument('--modes', nargs='+', choices=['sample', 'argmax'], default=['sample', 'argmax'])
    p.add_argument('--ticks', type=int, default=2400)
    harvest = p.add_mutually_exclusive_group()
    harvest.add_argument('--batch-three', action='store_true', help='Use 30-degree large turns and three-block pickup batches.')
    harvest.add_argument('--single-pickup', action='store_true', help='Approach to roughly one block and pick up each log before cutting more.')
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(seeds=a.seeds, modes=a.modes, ticks=a.ticks, policy_seed=0,
                    official_environment='v1.2.0', action_repeat=1, resolution=[64, 64],
                    checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    code_dir=str(CODE), features_sha256=hashlib.sha256((CODE / 'final_bc_wood/features.py').read_bytes()).hexdigest(),
                    code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((CODE / 'final_bc_wood').glob('*.py'))},
                    changes='wood branch only; no recipes, food or survival phase; unchanged movement/water safety',
                    training=False, purpose='development diagnostic, not final heldout score',
                    batch_three=a.batch_three, single_pickup=a.single_pickup,
                    reserved_seeds=[32149, 32211],
                    stopping='3 logs in inventory, death, or tick budget; one Minecraft instance')
    write_json(a.out / 'manifest.json', manifest)
    results = []
    for index, seed in enumerate(a.seeds):
        modes = a.modes if index % 2 == 0 else list(reversed(a.modes))
        for mode in modes:
            results.append(run_episode(seed, mode, a.ticks, a.out / ('%s_%d' % (mode, seed)),
                                       checkpoint=a.checkpoint, batch_three=a.batch_three, single_pickup=a.single_pickup))
            write_json(a.out / 'results.json', results)
    write_json(a.out / 'complete.json', {'episodes': len(results), 'status': 'complete'})


if __name__ == '__main__':
    main()
