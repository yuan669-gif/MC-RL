"""Single-tick lane corrections for JointMine's frozen four-tick miner.

Use class Candidate(MineAlignment, RecoveryDay).  The miner keeps choosing
the first heading, break duration, staircase depth and torch actions.  No
world identifiers or block/ray observations are consumed.
"""
import math
from collections import Counter

import numpy as np


def _turn(degrees):
    return (degrees + 180) % 360 - 180


def _camera(s, pitch, heading):
    return np.clip([pitch-s['pitch'], _turn(heading-s['yaw'])], -30, 30).astype('f')


def _lane(heading):
    # Minecraft positive yaw is clockwise. At yaw zero, right is -X.
    return (('x', -1), ('z', -1), ('x', 1), ('z', 1))[round(heading/90) % 4]


def _water(patch):
    red, green, blue = patch.astype('f').transpose(2, 0, 1)
    return bool(((blue > 45) & (blue > 1.32*green) & (blue > 1.55*red)).mean() > .48)


class Lane:
    """Keep a fixed target while strafing, even if a seam is crossed."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.goal = None
        self.still = self.stuck = self.steps = 0
        self.last = None
        self.alternate = False

    def step(self, s, heading):
        axis, sign = _lane(heading)
        x = s[axis]
        if self.goal is None:
            self.goal = math.floor(x) + .5
        error = self.goal - x
        self.steps += 1
        # Stop early to account for drag. Never attack in the shift window.
        if abs(error) <= .095:
            self.still += 1
            if self.still >= 4:
                return 'aligned', {}
            return 'mine_brake', dict(sneak=1)
        self.still = 0
        self.stuck = self.stuck + 1 if self.last is not None and abs(x-self.last) < .003 else 0
        self.last = x
        if self.steps > 35 or self.stuck >= 4:
            # One side of a seam may be unsupported. Stay crouched and try
            # the other tile under the footprint instead of forcing a fall.
            if self.steps <= 35 and not self.alternate and .19 <= abs(error) < .81:
                self.alternate = True
                self.goal -= math.copysign(1, error)
                self.stuck = 0
                error = self.goal - x
            else:
                return 'blocked', {}
        return 'mine_center', dict(sneak=1, right=int(error*sign>0), left=int(error*sign<0))


class MineAlignment:
    def __init__(self):
        super().__init__()
        self.mine_lane = Lane()
        self._alignment_counts = Counter()
        self._align_events = []
        self._aligning = True
        self._dry = 0
        self._afloat = 0
        self._last_xyz = None
        self._swim = None
        self._canopy = None
        self._first_cut = None
        self._site_failures = 0
        self._stall_passes = 0

    def _mine_reset(self, t, event, turn=0):
        m = self.miner
        if turn:
            m.heading = _turn(m.heading + turn)
        m.origin = None
        m.wait = m.blocked = 0
        m.replan()
        self.left = 0
        self._aligning = True
        self.mine_lane.reset()
        self._align_events.append([t, event, m.heading])

    def _mine_before(self, frame, t, s):
        m = self.miner
        pos = tuple(s[k] for k in 'xyz')
        still = self._last_xyz is not None and math.dist(pos, self._last_xyz) < .012
        self._last_xyz = pos
        grounded = abs(s['y'] - round(s['y'])) < .01 and s['air'] == 300
        self._dry = self._dry+1 if grounded and still else 0
        self._afloat = 0 if grounded else self._afloat+1
        # Air can refill before the player has reached land. Keep moving
        # towards the bank we just left until the feet are on solid ground.
        if (s['air'] < 300 or self._afloat >= 24) and self._swim is None:
            self._canopy = None
            self._mine_reset(t, 'water', 180)
            self._swim = t
        if self._swim is not None:
            dt = t - self._swim
            if dt >= 8 and self._dry >= 2:
                self._swim = None
                self._mine_reset(t, 'ashore')
            else:
                if dt and dt % 80 == 0:
                    m.heading = _turn(m.heading + 90)
                turn = _turn(m.heading - s['yaw'])
                return 'mine_swim', dict(jump=int(not grounded), forward=int(abs(turn) < 25 and not grounded),
                                         camera=_camera(s,-12,m.heading))
        if s['hand'] != 'wooden_pickaxe':
            return None
        axis, _ = _lane(m.heading)
        off = abs(s[axis] % 1 - .5)
        if not self._aligning:
            # Check only after the normal walk and settle windows. The
            # underlying hybrid updates its blocked counter on the next call.
            if self.left or not grounded or t-self.mine_start < m.wait:
                return None
            if m.origin is not None:
                travel = math.dist(m.origin, (s['x'],s['z']))
                if travel >= .2:
                    self._stall_passes = self._site_failures = 0
                elif m.blocked >= 1:
                    self._stall_passes += 1
                    # Retry the same face once from the centre. A second
                    # pair of blocked walks means the face itself is stuck.
                    divert = self._stall_passes >= 2
                    if divert:
                        self._site_failures += 1
                        self._stall_passes = 0
                    self._mine_reset(t, 'blocked_face' if divert else 'blocked_walk', 90 if divert else 0)
            if not self._aligning and off > .17:
                self._mine_reset(t, 'drift')
            if not self._aligning:
                return None
        if self._site_failures >= 4:
            self.reason = 'unsafe_mine_site'
            return 'mine_abort', dict(sneak=1)
        if not grounded:
            # A fall can pass through integer Y. No swings until stationary.
            return 'mine_land', dict(sneak=1)
        if abs(_turn(m.heading-s['yaw'])) > .8 or abs(s['pitch']-89) > 1:
            return 'mine_face', dict(sneak=1,camera=_camera(s,89,m.heading))
        if self._canopy is not None:
            start, x, z = self._canopy
            if t-start < 38 and math.hypot(x-s['x'],z-s['z']) < 1.7:
                return 'mine_leave_crown', dict(sneak=1,forward=1)
            self._canopy = None
            self.mine_lane.reset()
        # At 89 degrees the central patch is directly below the player.
        h,w = frame.shape[:2]
        support = frame[7*h//16:9*h//16,7*w//16:9*w//16]
        if _water(support):
            self._site_failures += 1
            self._mine_reset(t,'water_edge',180)
            self._canopy = (t,s['x'],s['z'])
            return 'mine_shore', dict(sneak=1)
        name, keys = self.mine_lane.step(s, m.heading)
        if name == 'blocked':
            self._site_failures += 1
            self._mine_reset(t, 'blocked_lane', 90)
            return 'mine_reorient', dict(sneak=1)
        if name != 'aligned':
            return name, keys
        if self._dry < 2:
            return 'mine_brake', dict(sneak=1)
        self._alignment_counts['aligned'] += 1
        self._aligning = False
        self._align_events.append([t, 'aligned', m.heading, round(s[axis]%1, 5)])
        if self._first_cut is None and m.stone_depth is None:
            m.base = round(s['y'])
        m.replan()
        self.left = 0
        return None

    def act(self, obs, env, t, s):
        if self.phase != 'mine':
            return super().act(obs,env,t,s)
        m = self.miner
        frame = obs['pov']
        if m.heading is not None and not (s['torch'] or s['coal']):
            # Never replace a safety intervention, a meal, or a tool change.
            safe = (t >= self.safety.until and
                    (self.safety.hp is None or s['life'] >= self.safety.hp)
                    and not self.safety.detect_heat(frame))
            if safe and not self.meal.ready(t,s) and not self.meal.restore:
                step = self._mine_before(frame,t,s)
                if step:
                    label, keys = step
                    self.left = 0
                    self.actions[label] += 1
                    self._alignment_counts[label] += 1
                    a = env.action_space.no_op()
                    a.update(keys)
                    return a,label,dict(heading=m.heading, target_lane=self.mine_lane.goal, keys=keys)
        a, name, info = super().act(obs,env,t,s)
        if name in ('flee','lava_turn','landing_brake','daylight') and m.heading is not None:
            if not self._aligning or self.mine_lane.goal is not None:
                self._mine_reset(t, name)
        elif name == 'equip_pickaxe' and self._aligning:
            a['sneak'] = 1
        elif name == 'chop' and self._aligning:
            # A fixture may start with the pick already held, facing the
            # first block. Let BC set the heading but postpone this swing.
            self.actions[name] -= 1
            self._mine_reset(t,'first_heading')
            a = env.action_space.no_op()
            a['sneak'] = 1
            return a,'mine_brake',dict(heading=m.heading)
        elif name == 'chop' and self._first_cut is None:
            axis, _ = _lane(m.heading)
            self._first_cut = dict(tick=t,heading=m.heading,lateral=s[axis]%1,y=s['y'])
        return a,name,info

    def summary(self, t, s):
        data = super().summary(t,s)
        data['mining']['alignment'] = dict(actions=dict(self._alignment_counts),
                                           events=self._align_events,first_cut=self._first_cut)
        return data
