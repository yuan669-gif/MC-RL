"""Harvest one log at a time after the standard RGB approach."""

import math

import numpy as np

from wood_batch_controller import break_evidence, matches_bark, xyz


NEAR_TRUNK_WIDTH = 20.
CUT_CHUNKS = 12
PICKUP_STEPS = 5


def ground_at_crosshair(frame):
    red, green, blue = frame[28:36, 28:36].astype(np.float32).transpose(2, 0, 1)
    dirt = ((red > 1.34 * green) & (red < 1.46 * green)
            & (blue > .65 * green) & (blue < .73 * green))
    grass = green > 1.09 * red
    return (dirt | grass).mean() >= .6


def opening_below(before, after):
    """When the center stays dark, test for newly exposed ground below it."""
    old = before.astype(np.float32)
    now = after.astype(np.float32)
    change = now - old
    drift = np.median(change, axis=(0, 1))
    below = np.s_[32:44, 26:38]
    delta = (change - drift).mean(axis=2)[below]
    r, g, b = now[below].transpose(2, 0, 1)
    ground = (g > 1.04*r) & (g > 1.15*b)
    return bool((delta > 32).mean() >= .45 and ((delta > 32) & ground).mean() >= .18)


class SingleWood:
    corner_pickup = False
    minimum_chunks = 8

    def __init__(self, confirm):
        self.confirm = confirm
        self.phase = 'idle'
        self.attempts = []
        self.pickup_key = 'forward'
        self.missed_pickup = None
        self.last_unconfirmed = None

    @property
    def active(self):
        return self.phase != 'idle'

    def start(self, frame, state, standoff):
        if self.missed_pickup is not None:
            position, logs = self.missed_pickup
            if state['log'] <= logs and math.dist(position, xyz(state)) < 1.6:
                return None
            self.missed_pickup = None
        self.standoff = standoff
        self.trunk_pose = xyz(state)
        self.initial_pitch = state['pitch']
        self.yaw = state['yaw']
        self.bark_rgb = np.median(frame[30:34, 30:34], axis=(0, 1))
        self.tried_pitches = []
        self.cut_offset = 0
        self.pitches = []
        for offset in (1, -1, 2, -2):
            tangent = math.tan(math.radians(self.initial_pitch)) + offset / max(.42, standoff)
            aim = math.degrees(math.atan(tangent))
            self.pitches.extend((offset, aim + delta) for delta in (0, 9, -9) if abs(aim + delta) <= 80)
        return self._start_cut(frame, state)

    def _start_cut(self, frame, state):
        self.phase = 'cut'
        self.reference = frame.copy()
        self.cut_pose = xyz(state)
        self.cut_pitch = state['pitch']
        self.start_logs = state['log']
        self.cut_chunks = 1
        self.pickup_moves = 0
        self.pickup_key = 'forward'
        self.corner_steps = 0
        self.tried_jump = False
        self.waits = 0
        self.removed = False
        return 'chop'

    def motion_steps(self, steps, macro):
        # Check the inventory and the aimed surface after every eight attack ticks.
        if macro == 'tree_step' and self.phase == 'pickup':
            return [{self.pickup_key: 1}]
        return steps[:1] if macro == 'chop' else steps

    def _corner_step(self, state):
        """After a blocked jump, correct lateral drift then approach the cut face."""
        dx, dz = state['x'] - self.cut_pose[0], state['z'] - self.cut_pose[2]
        if (math.hypot(dx, dz) > 1.85 or abs(state['y'] - self.cut_pose[1]) > 1.4
                or self.corner_steps >= 14):
            return self._finish('pickup_timeout', state)
        yaw = math.radians(self.yaw)
        across = -math.cos(yaw)*dx - math.sin(yaw)*dz
        if self.corner_steps == 0:
            self.corner_side = 'right' if across <= 0 else 'left'
        # Clear the width of the obstacle before jumping back toward the drop.
        if abs(across) >= .85:
            self.corner_steps = 14
            self.pickup_moves += 1
            return 'forward_jump'
        self.pickup_key = self.corner_side
        self.corner_steps += 1
        self.pickup_moves += 1
        return 'tree_step'

    def _record(self, reason, state):
        self.attempts.append(dict(reason=reason, logs_gained=int(state['log'] - self.start_logs),
                                  confirmed_break=self.removed or state['log'] > self.start_logs,
                                  pickup_moves=self.pickup_moves, automatic_pickup=state['log'] > self.start_logs and not self.pickup_moves,
                                  cut_pitch=self.cut_pitch, position=self.cut_pose, estimated_horizontal_range=self.standoff,
                                  attack_ticks=8 * self.cut_chunks))

    def _finish(self, reason, state):
        if self.phase not in ('idle', 'scan'):
            if reason == 'block_break_not_confirmed':
                # Never spend the episode chopping through the same empty gap.
                if (self.last_unconfirmed is not None
                        and math.dist(self.last_unconfirmed, self.cut_pose) < .45):
                    self.missed_pickup = self.cut_pose, self.start_logs
                    self.last_unconfirmed = None
                else:
                    self.last_unconfirmed = self.cut_pose
            if self.removed and state['log'] <= self.start_logs:
                self.missed_pickup = self.cut_pose, self.start_logs
            self._record(reason, state)
        self.phase = 'idle'
        return 'noop'

    def finish_episode(self, state):
        if self.active:
            self._finish('log_collected' if state['log'] > self.start_logs else 'episode_ended', state)

    def _next_pitch(self, state):
        self.phase = 'scan'
        while self.pitches:
            offset, candidate = self.pitches.pop(0)
            if all(abs(candidate - previous) >= 8 for previous in self.tried_pitches):
                self.cut_offset = offset
                state['_tree_target_pitch'] = candidate
                return 'tree_aim'
        return self._finish('trunk_scan_exhausted', state)

    def choose(self, frame, state):
        if state['life'] < 8 or state['air'] < 290:
            return self._finish('unsafe', state)
        if self.phase == 'scan':
            if math.dist(xyz(state), self.trunk_pose) > .45:
                return self._finish('trunk_alignment_lost', state)
            if state['pitch'] > 0 and ground_at_crosshair(frame):
                return self._next_pitch(state)
            color = np.median(frame[30:34, 30:34], axis=(0, 1))
            if matches_bark(color, self.bark_rgb) and self.confirm(frame):
                return self._start_cut(frame, state)
            return self._next_pitch(state)
        if state['log'] > self.start_logs:
            self.last_unconfirmed = None
            self._record('log_collected', state)
            self.tried_pitches.append(self.cut_pitch)
            # The +/-9 degree alternatives all refer to the same log.
            self.pitches = [p for p in self.pitches if p[0] != self.cut_offset]
            return self._next_pitch(state)
        if self.phase == 'pickup':
            if self.waits < 3:
                self.waits += 1
                return 'noop'
            if self.pickup_moves < PICKUP_STEPS:
                self.pickup_moves += 1
                return 'tree_step'
            if not self.tried_jump and math.dist(xyz(state), self.cut_pose) < .2:
                self.tried_jump = True
                self.pickup_moves += 1
                return 'forward_jump'
            if self.waits == 3:
                self.waits += 1
                return 'noop'
            if self.corner_pickup and self.tried_jump and self.removed:
                return self._corner_step(state)
            return self._finish('pickup_timeout', state)

        if math.dist(xyz(state), self.cut_pose) > .22 or abs((state['yaw'] - self.yaw + 180) % 360 - 180) > .5:
            return self._finish('trunk_alignment_lost', state)
        # Ignore mining cracks while a bare-hand cut is still in progress.
        changed = self.cut_chunks >= self.minimum_chunks and break_evidence(self.reference, frame, first_cut=True)['removed']
        if not changed and self.cut_chunks >= self.minimum_chunks and abs(self.cut_pitch) < 15:
            changed = opening_below(self.reference, frame)
        if changed and self.phase == 'verify':
            self.removed = True
            self.phase = 'pickup'
            return 'noop'
        if changed:
            self.phase = 'verify'
            return 'noop'
        if self.cut_chunks >= CUT_CHUNKS:
            return self._finish('block_break_not_confirmed', state)
        self.phase = 'cut'
        self.cut_chunks += 1
        return 'chop'
