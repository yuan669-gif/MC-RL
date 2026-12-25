"""Observation-only lava retreat and bounded search when wood progress stops."""
import math

import numpy as np

from wood_shore_escape import shore_features


def lava_pixels(frame):
    r, g, b = frame[30:60, 16:48].astype(np.float32).transpose(2, 0, 1)
    return int(((r >= 170) & (g > 45) & (g < .63*r) & (b < .32*r)).sum())


class Exploration:
    def __init__(self):
        self.escape = []
        self.retreat_after = 0
        self.next_scan = 640
        self.history = []
        self.dead_ends = []
        self.reset_route()

    def reject_heading(self, state, tick):
        if self.heading is not None:
            pos = state['x'], state['z']
            self.dead_ends = (self.dead_ends + [(pos, self.heading)])[-5:]
            self.next_scan = tick + 48
        self.reset_route()

    def view_score(self, frame, pos, yaw, water, canopy):
        # A wall of sand or dirt above the horizon is not a walkable bank.
        r, g, b = frame[5:24, 20:44].astype(np.float32).transpose(2, 0, 1)
        wall = ((r > .96*g) & (b < .88*r) & (r > 100)).mean()
        repeated = any(math.dist(pos, old) < 5 and abs((yaw-direction+180)%360-180) <= 45
                       for old, direction in self.dead_ends)
        angle = math.radians(yaw)
        ahead = pos[0]-14*math.sin(angle), pos[1]+14*math.cos(angle)
        novelty = min(math.dist(ahead, p) for p in self.history)
        return canopy - 1700*water + 35*novelty - 1350*wall - 900*repeated

    def reset_route(self):
        self.scan = []
        self.heading = None
        self.moves = 0
        self.last = None
        self.blocked = 0

    def hazard(self, frame, state, tick, probe):
        # When submerged, prioritize surfacing. Never back up repeatedly if
        # the player is already burning and the flame overlay fills the POV.
        if state['air'] < 300:
            self.escape.clear()
            return None
        pixels = lava_pixels(frame)
        if not self.escape and pixels >= 10:
            self.reset_route()
            self.next_scan = max(self.next_scan, tick + 160)
            self.escape = ['turn_right_big'] * 4
            if tick >= self.retreat_after:
                self.escape.insert(0, 'back')
                self.retreat_after = tick + 128
        if self.escape:
            probe['lava_pixels'] = pixels
            return self.escape.pop(0)
        return None

    def search(self, frame, state, tick, last_gain, probe):
        if tick < max(self.next_scan, last_gain + 640):
            self.reset_route()
            return None
        if abs(state['pitch']) > 10:
            probe['explore'] = 'level'
            return 'look_level'
        yaw = state['yaw']
        pos = state['x'], state['z']
        water, canopy = shore_features(frame)
        if self.heading is None:
            if not self.scan:
                self.history = (self.history + [pos])[-8:]
            score = self.view_score(frame, pos, yaw, water, canopy)
            self.scan.append((score, yaw))
            if len(self.scan) < 12:
                probe['explore'] = 'scan'
                return 'turn_right_big'
            self.heading = max(self.scan, key=lambda pair: pair[0])[1]
        delta = (self.heading - yaw + 180) % 360 - 180
        probe['explore_heading'] = self.heading
        if abs(delta) > 16:
            probe['explore'] = 'turn'
            return 'turn_right_big' if delta > 0 else 'turn_left_big'
        if self.last is not None:
            self.blocked = self.blocked+1 if math.dist(pos, self.last) < .15 else 0
        if self.blocked >= 3:
            self.reject_heading(state, tick)
            return None
        if water > .22 or self.moves >= 16:
            self.reset_route()
            self.next_scan = tick + 224
            return None
        self.moves += 1
        self.last = pos
        probe['explore'] = 'advance'
        return 'forward_jump' if self.blocked else 'forward'
