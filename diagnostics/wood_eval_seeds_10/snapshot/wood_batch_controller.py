"""Three-block harvesting using standard RGB, motion and inventory only."""

import math

import numpy as np
from scipy.ndimage import find_objects, label


CUT_ORDER = ('initial', 'below', 'above')
BATCH_SIZE = len(CUT_ORDER)
BIG_YAW = 30.0
MAX_PICKUP_MACROS = 16
MAX_PICKUP_SWEEP_STEPS = 64
MAX_PICKUP_GUIDED_STEPS = 42
ASSUMED_STANDOFF = 2.6


def macro_turn_steps(steps, macro):
    if macro in ('turn_left_big', 'turn_right_big'):
        return [dict(step, camera=np.asarray(step['camera'], dtype=np.float32) * np.array([1., BIG_YAW / 60.], np.float32))
                for step in steps]
    return steps


def center_patch(frame):
    return frame[29:35, 29:35].astype(np.float32)


def break_evidence(before, after, first_cut=False):
    # Ignore whole-frame brightness drift. Check only the centered surface
    # while holding the pose still, after the attack animation has settled.
    drift = np.median(after.astype(np.int16) - before.astype(np.int16), axis=(0, 1))
    delta = np.abs(center_patch(after) - center_patch(before) - drift).mean(axis=-1)
    core = delta[1:5, 1:5]
    evidence = dict(patch_change=float(delta.mean()), changed_fraction=float((delta >= 16).mean()),
                    core_change=float(core.mean()), core_changed_fraction=float((core >= 16).mean()))
    # A distant log may only occupy the center of the patch. Keep a stronger
    # change requirement there so small cracks do not count as a removal.
    broad_change = evidence['patch_change'] >= 18 and evidence['changed_fraction'] >= .5
    core_change = (evidence['patch_change'] >= 24 and evidence['core_change'] >= 32
                   and evidence['core_changed_fraction'] >= 2 / 3)
    # At an oblique first aim, the unchanged pixels can belong to a neighboring
    # log. Look for a coherent changed area inside the patch, away from its rim.
    strong = core >= 32
    adjacent = strong[:-1, :-1] & strong[1:, :-1] & strong[:-1, 1:] & strong[1:, 1:]
    edge_change = (first_cut and evidence['patch_change'] >= 24 and evidence['core_change'] >= 40
                   and evidence['core_changed_fraction'] >= .5 and bool(adjacent.any()))
    evidence['removed'] = broad_change or core_change or edge_change
    return evidence


def xyz(state):
    return tuple(state[k] for k in ('x', 'y', 'z'))


def matches_bark(current, reference):
    if np.abs(current - reference).mean() <= 42:
        return True
    # A canopy can darken the next face while preserving its bark color.
    brightness_ratio = current.mean() / max(1., reference.mean())
    return .65 <= brightness_ratio <= 1.5 and np.abs(current / brightness_ratio - reference).mean() <= 12


def pale_drop_offset(frame):
    """Locate a small pale dropped item on grass in the level camera view."""
    red, green, blue = frame.astype(np.int16).transpose(2, 0, 1)
    pale = (red >= 103) & (green >= 93) & (blue >= 72)
    pale &= (red >= green - 7) & (green >= blue - 6) & (red - blue <= 68)
    pale[:36] = False
    grass = (green > 1.06 * red) & (green > 1.09 * blue)
    regions, _ = label(pale, structure=np.ones((3, 3)))
    candidates = []
    for index, (ys, xs) in enumerate(find_objects(regions), 1):
        width, height = xs.stop - xs.start, ys.stop - ys.start
        area = (regions[ys, xs] == index).sum()
        x, y = (xs.start + xs.stop - 1) / 2, ys.stop - 1
        if not (2 <= height <= 10 and width <= 9 and 2 <= area <= 40 and 9 <= x <= 54 and y >= 38):
            continue
        ground = grass[max(36, ys.start - 3):min(64, ys.stop + 3), max(0, xs.start - 3):min(64, xs.stop + 3)]
        if ground.mean() < .60:
            continue
        # The 64 px game view has a focal length of about 14 px. The floor
        # projects below eye height, allowing a coarse lateral offset estimate.
        depth = 22. / (y - 31.5)
        lateral = depth * (x - 31.5) / 14.
        if abs(lateral) <= 1.45:
            candidates.append((depth, lateral))
    return min(candidates, default=None)


class WoodBatch:
    def __init__(self, confirm):
        self.confirm = confirm
        self.phase = 'idle'
        self.attempts = []

    @property
    def active(self):
        return self.phase != 'idle'

    def start(self, frame, state, standoff=ASSUMED_STANDOFF):
        if not self.confirm(frame):
            return None
        self.origin = xyz(state)
        self.yaw = state['yaw']
        self.start_logs = state['log']
        self.standoff = standoff
        self.confirmed = 0
        self.breaks = []
        self.pitches = []
        self.checks = []
        self.bark_rgb = np.median(frame[30:34, 30:34], axis=(0, 1)).astype(np.float32)
        self.pickup_moves = 0
        self.pickup_started = False
        self.pickup_key = None
        self.guided_steps = 0
        self.last_pickup_gain = None
        self.last_pickup_logs = state['log']
        self.pale_pickup = self.bark_rgb.mean() >= 90 and np.ptp(self.bark_rgb) <= 35
        self.stalls = 0
        return self._start_cut(frame, state)

    def _start_cut(self, frame, state):
        self.reference = frame.copy()
        self.cut_pitch = state['pitch']
        self.stroke_count = 1
        self.phase = 'cut'
        return 'chop'

    def _finish(self, reason, state):
        self.attempts.append(dict(confirmed_breaks=self.confirmed, pickup_started=self.pickup_started,
                                  logs_gained=int(state['log'] - self.start_logs), reason=reason,
                                  breaks=self.breaks, checks=self.checks, pickup_moves=self.pickup_moves))
        self.phase = 'idle'
        return 'noop'

    def finish_episode(self, state):
        if self.active:
            complete = self.pickup_started and state['log'] - self.start_logs >= BATCH_SIZE
            self._finish('batch_collected' if complete else 'episode_ended', state)

    def _nearby_pitches(self, pitch, direction):
        # Look one block along the same trunk, with a small distance tolerance.
        tangent = math.tan(math.radians(pitch)) + direction / self.standoff
        preferred = math.degrees(math.atan(tangent))
        return [preferred + offset for offset in (0, 5, -5, 10, -10)
                if abs(preferred + offset) <= 65 and direction * (preferred + offset - pitch) >= 6]

    def _next_pitch(self, state):
        if not self.pitches:
            return self._finish('next_trunk_block_not_confirmed', state)
        state['_tree_target_pitch'] = self.pitches.pop(0)
        self.phase = 'scan_settle'
        return 'tree_aim'

    def motion_steps(self, steps, macro):
        if macro == 'tree_step' and self.phase in ('pickup_guided', 'pickup_sweep'):
            return [{self.pickup_key: 1}]
        return steps

    def _pickup_offsets(self, state):
        yaw = math.radians(self.yaw)
        dx, dz = state['x'] - self.origin[0], state['z'] - self.origin[2]
        along = -math.sin(yaw) * dx + math.cos(yaw) * dz
        across = -math.cos(yaw) * dx - math.sin(yaw) * dz
        return along, across

    def _start_sweep(self, state):
        self.phase = 'pickup_sweep'
        self.sweep_steps = 0
        if self.pale_pickup:
            anchor = self.last_pickup_gain if self.last_pickup_gain is not None else self.standoff
            near, far = max(.8, anchor - .9), min(5.9, anchor + .9)
            self.sweep_points = [(far, 0.), (far, 1.05), (near, 1.05), (near, -1.05), (far, -1.05)]
        else:
            self.sweep_points = [(self.standoff, 0.), (self.standoff, .85), (self.standoff, -.85)]
        return self._sweep(state)

    def _settle_pickup(self, reason):
        self.phase = 'pickup_settle'
        self.pickup_finish_reason = reason
        return 'noop'

    def _sweep(self, state):
        if self.sweep_steps >= MAX_PICKUP_SWEEP_STEPS or state['y'] < self.origin[1] - 1.25:
            return self._settle_pickup('pickup_obstructed_or_exhausted')
        along, across = self._pickup_offsets(state)
        while self.sweep_points:
            target_along, target_across = self.sweep_points[0]
            forward, right = target_along - along, target_across - across
            if max(abs(forward), abs(right)) > .32:
                if abs(forward) >= abs(right):
                    self.pickup_key = 'forward' if forward > 0 else 'back'
                else:
                    self.pickup_key = 'right' if right > 0 else 'left'
                self.sweep_steps += 1
                self.pickup_moves += 1
                return 'tree_step'
            self.sweep_points.pop(0)
        return self._settle_pickup('pickup_sweep_finished')

    def _guided_pickup(self, frame, state):
        along, across = self._pickup_offsets(state)
        if state['y'] < self.origin[1] - 1.25:
            return self._settle_pickup('pickup_obstructed_or_exhausted')
        if state['log'] > self.last_pickup_logs:
            self.last_pickup_logs = state['log']
            self.last_pickup_gain = along
        if self.guided_steps >= MAX_PICKUP_GUIDED_STEPS or along >= 5.9:
            return self._start_sweep(state)
        self.pickup_key = 'forward'
        goal = pale_drop_offset(frame)
        if goal is not None:
            _, lateral = goal
            if abs(lateral) > .32 and abs(across + lateral) <= 1.55:
                self.pickup_key = 'right' if lateral > 0 else 'left'
        self.guided_steps += 1
        self.pickup_moves += 1
        return 'tree_step'

    def choose(self, frame, state):
        if state['life'] < 8 or state['air'] < 290:
            return self._finish('unsafe', state)

        if self.phase in ('pickup', 'pickup_guided', 'pickup_sweep', 'pickup_settle'):
            if state['log'] - self.start_logs >= BATCH_SIZE:
                return self._finish('batch_collected', state)
            if self.phase == 'pickup_settle':
                return self._finish(self.pickup_finish_reason, state)
            if self.phase == 'pickup_sweep':
                return self._sweep(state)
            if self.phase == 'pickup_guided':
                return self._guided_pickup(frame, state)
            now = xyz(state)
            if self.pickup_moves:
                self.stalls = self.stalls + 1 if math.dist(now, self.last_pickup_pos) < .12 else 0
            if self.stalls >= 2:
                return self._settle_pickup('pickup_obstructed_or_exhausted')
            if self.pickup_moves >= MAX_PICKUP_MACROS or math.dist(now, self.origin) >= 3.8:
                return self._start_sweep(state)
            self.pickup_moves += 1
            self.last_pickup_pos = now
            return 'forward'

        if math.dist(xyz(state), self.origin) > .20 or abs((state['yaw'] - self.yaw + 180) % 360 - 180) > .5:
            return self._finish('trunk_alignment_lost', state)
        if self.phase == 'cut':
            if abs(state['pitch'] - self.cut_pitch) > .7:
                return self._finish('cut_view_changed', state)
            if self.stroke_count < 2:
                self.stroke_count += 1
                return 'chop'
            self.phase = 'verify_first'
            return 'noop'
        if self.phase in ('verify_first', 'verify_second'):
            if abs(state['pitch'] - self.cut_pitch) > .7:
                return self._finish('cut_view_changed', state)
            evidence = break_evidence(self.reference, frame, first_cut=self.confirmed == 0)
            check = dict(target=CUT_ORDER[self.confirmed], pitch=self.cut_pitch, phase=self.phase, **evidence)
            self.checks.append(check)
            if not evidence['removed']:
                if self.pitches:
                    # Keep the current target and try the remaining aim angles.
                    return self._next_pitch(state)
                return self._finish('block_break_not_confirmed', state)
            if self.phase == 'verify_first':
                self.phase = 'verify_second'
                return 'noop'
            self.breaks.append(check)
            self.confirmed += 1
            if self.confirmed < BATCH_SIZE:
                direction = 1 if CUT_ORDER[self.confirmed] == 'below' else -1
                self.pitches = self._nearby_pitches(self.breaks[0]['pitch'], direction)
                return self._next_pitch(state)
            self.pickup_started = True
            self.phase = 'pickup_guided' if self.pale_pickup else 'pickup'
            return 'look_level'
        if self.phase == 'scan_settle':
            self.phase = 'scan'
            return 'noop'
        if self.phase == 'scan':
            current = np.median(frame[30:34, 30:34], axis=(0, 1))
            if matches_bark(current, self.bark_rgb) and self.confirm(frame):
                return self._start_cut(frame, state)
            return self._next_pitch(state)
        raise RuntimeError(f'Unexpected batch phase: {self.phase}')
