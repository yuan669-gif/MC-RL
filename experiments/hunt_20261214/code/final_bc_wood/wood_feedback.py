"""Disclosed feedback controller. Uses only inventory and own action history."""
class WoodFeedback:
    def __init__(self, swing_budget=192):
        self.swing_budget = swing_budget
        self.swing_ticks = 0
        self.last = None
        self.escape = []
        self.recoveries = 0
        self.reason = None

    def filter(self, proposal, state, tick, previous):
        self.reason = None
        gained = False
        wrong_material = False
        if self.last is not None:
            last_tick, logs, dirt, stone = self.last
            gained = state['log'] > logs
            wrong_material = (previous in ('chop', 'attack') and
                              (state['dirt'] > dirt or state['cobblestone'] > stone))
            if previous in ('chop', 'attack'):
                self.swing_ticks += max(0, tick - last_tick)
        self.last = (tick, state['log'], state['dirt'], state['cobblestone'])
        if gained:
            self.swing_ticks = 0
            self.escape = []
        elif not self.escape and (wrong_material or self.swing_ticks >= self.swing_budget):
            self.reason = 'wrong_material' if wrong_material else 'no_log_progress'
            self.recoveries += 1
            turn = 'turn_right_big' if self.recoveries % 2 else 'turn_left_big'
            self.escape = ['back', 'look_level', turn, 'forward']
            self.swing_ticks = 0
        if self.escape:
            return self.escape.pop(0)
        return proposal
