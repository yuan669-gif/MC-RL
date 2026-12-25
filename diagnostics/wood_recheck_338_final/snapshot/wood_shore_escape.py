"""Short, observation-only escapes for the single-log diagnostic controller."""
import math
from collections import deque

import numpy as np


def shore_features(frame):
    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    blue = (b > r * 1.25) & (b > g * 1.12) & (b > 63.75)
    water = float(blue[40:60, 18:46].mean())
    # Prefer a wooded bank over a bare cliff. Do not mistake sky for land.
    band = np.s_[16:33, 24:40]
    land = (b < 1.02 * g) & (g > 12)
    crown = (g > 1.17 * r) & (g > 1.8 * b) & (g > 7)
    return water, float(land[band].sum() + 5 * crown[band].sum())


class ShoreEscape:
    def __init__(self):
        self.views = deque(maxlen=8)
        self.active = False
        self.heading = None
        self.scan = []
        self.dry = self.stuck = self.swims = 0
        self.last_move = None

    def choose(self, frame, state):
        pos = (state['x'], state['z'])
        water, score = shore_features(frame)
        submerged = state['air'] < 300
        yaw = state['yaw']
        if not self.active:
            # A single blue view should still cause ordinary water avoidance.
            if water < .6 or abs(state['pitch']) > 12:
                self.views.clear()
            else:
                self.views.append((pos, yaw))
            trapped = (len(self.views) == self.views.maxlen and
                       all(math.dist(pos, p) < .35 for p, _ in self.views) and
                       any(abs((y - yaw + 180) % 360 - 180) >= 45 for _, y in self.views))
            if not (submerged or trapped):
                return None
            self.active = True
            self.views.clear()
        if submerged:
            self.dry = 0
            self.last_move = None
            return 'surface', 'forward_jump'
        if abs(state['pitch']) > 8:
            return 'level', 'look_level'
        self.dry = self.dry + 1 if water < .12 else 0
        if self.dry >= 3:
            self.__init__()
            return None
        if self.last_move is not None:
            self.stuck = self.stuck + 1 if math.dist(pos, self.last_move) < .15 else 0
            self.last_move = None
        if self.stuck >= 3:
            self.heading = yaw + 60
            self.stuck = self.swims = 0
        if self.heading is None:
            self.scan.append((score, yaw))
            if len(self.scan) < 12:
                return 'scan_bank', 'turn_right_big'
            self.heading = max(self.scan, key=lambda item: item[0])[1]
            self.scan.clear()
        delta = (self.heading - yaw + 180) % 360 - 180
        if abs(delta) > 16:
            return 'face_bank', 'turn_right_big' if delta > 0 else 'turn_left_big'
        self.last_move = pos
        self.swims += 1
        if self.swims >= 52:
            self.swims = 0
            self.heading = None
        return 'swim_bank', 'forward_jump'
