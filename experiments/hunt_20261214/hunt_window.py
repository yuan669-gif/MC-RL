"""Standalone bounded hunt option. DayAgent and submission do not import it.

Call step at each real game tick, starting only between macros. The caller
owns the global clock and memory, and must advance both during this option.
A None result means run the normal policy on this very tick. Otherwise apply
the returned action updates to a fresh no_op. Use a new instance per episode.
"""
from pursuit import snapshot


class HuntWindow:
    def __init__(self, make_hunter, budget=1200, deadline=6000):
        if not (0 < budget <= deadline <= 6000):
            raise ValueError('invalid hunt budget')
        self.make_hunter = make_hunter
        self.budget = budget
        self.deadline = deadline
        self.start = None
        self.reason = None
        self.last_tick = None
        self.decision = None

    def finish(self, reason):
        self.reason = reason
        self.decision = None
        return None

    def step(self, obs, tick):
        self.decision = None
        if self.reason:
            return None
        state = snapshot(obs)
        if state['meat']:
            return self.finish('meat')
        if tick >= self.deadline:
            return self.finish('deadline')
        if self.start is None:
            if min(state['wooden_sword'], state['wooden_pickaxe']) < 1:
                return None
            if state['air'] < 300 or state['life'] < 14 or state['food'] < 7:
                return None
            if obs['pov'].shape != (128,128,3):
                raise ValueError('native 128x128 frames required')
            self.hunter = self.make_hunter()
            self.start = tick
        elif tick != self.last_tick + 1:
            return self.finish('interrupted')
        self.last_tick = tick
        elapsed = tick-self.start
        if elapsed >= self.budget:
            return self.finish('budget')
        if state['life'] < 12 or state['air'] < 300 or state['food'] < 7:
            return self.finish('recover')
        if state['wooden_sword'] < 1:
            return self.finish('lost_sword')
        phase = elapsed % 4
        if not phase:
            self.row,self.motion = self.hunter.choose(obs,elapsed)
            if self.row['action']=='stop':
                return self.finish('stop')
            self.decision = self.row
        action = dict(self.motion)
        if phase >= self.row.get('walk_ticks',4):
            action['forward'] = 0
        if phase:
            action['attack'] = 0
            action['equip'] = 'none'
        return action
