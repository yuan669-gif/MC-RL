"""Offline wood-search reward component. Create one instance per episode.

Call step with consecutive standard snapshots, the executed macro and actual
elapsed game ticks. The return value is an additive training signal only.
"""

import math


class WoodNavigationReward:
    RADIUS = 4.0
    BLOCKED_TICKS = 16
    LOCAL_TICKS = 160
    EXIT_TICKS = 24

    def __init__(self):
        self.visited = []
        self.dry_wait = 0
        self._clear_stall()

    def _clear_stall(self):
        self.anchor = None
        self.blocked_ticks = 0
        self.local_ticks = 0
        self.penalty_ticks = 0
        self.exit_ticks = 0
        self.exit_forward = 0.

    @staticmethod
    def _cost(ticks):
        # Integrate over time so splitting one macro into microsteps is neutral.
        return (.01 * min(ticks, 80) + .02 * max(0, ticks - 80)) / 8

    def step(self, prev, state, macro, ticks, *, harvesting=False, water_recovery=False):
        """Score navigation only. Exclude the controller's cut, scan and pickup phases."""
        if ticks <= 0:
            return 0.
        if water_recovery or min(prev['air'], state['air']) < 290:
            self.dry_wait = 32
            self._clear_stall()
            return 0.
        if self.dry_wait:
            self.dry_wait = max(0, self.dry_wait - ticks)
            self._clear_stall()
            return 0.
        if state['life'] < 8 or state['life'] < prev['life'] or state['log'] > prev['log']:
            self._clear_stall()
            return 0.
        if harvesting:
            self._clear_stall()
            return 0.
        if macro in ('chop', 'attack', 'tree_aim'):
            self.exit_ticks = 0
            self.exit_forward = 0.
            return 0.

        before = prev['x'], prev['z']
        here = state['x'], state['z']
        if not self.visited:
            self.visited.append(before)
        fresh = all(math.dist(here, area) >= self.RADIUS for area in self.visited)
        forward = macro in ('forward', 'forward_jump', 'tree_step')
        walking = forward or macro == 'back'
        moved = math.dist(here, before)
        moving = moved >= .15 * ticks / 8
        approaching = macro == 'tree_step' and moving

        if self.anchor is None:
            # Track genuine progress across turns, including repeated visits to
            # old ground. Vertical jumps do not contribute to displacement.
            if fresh and walking and moving:
                self.visited.append(here)
                self._clear_stall()
                return 0.
            if approaching:
                self.blocked_ticks = 0
                return 0.
            self.local_ticks += ticks
            if walking and not moving:
                self.blocked_ticks += ticks
            else:
                self.blocked_ticks = 0
            if self.blocked_ticks < self.BLOCKED_TICKS and self.local_ticks < self.LOCAL_TICKS:
                return 0.
            self.anchor = here
            return 0.

        distance = math.dist(here, self.anchor)
        if fresh and distance >= self.RADIUS:
            self.exit_ticks += ticks
            if forward:
                self.exit_forward += max(0., distance - math.dist(before, self.anchor))
            if (self.exit_ticks >= self.EXIT_TICKS and distance >= self.RADIUS + 1
                    and self.exit_forward >= 1 and forward and moving):
                # Pay only once. A manufactured stall followed by escape costs
                # more than it earns, even before discounting.
                bonus = min(.20, .75 * self._cost(self.penalty_ticks))
                self.visited.append(here)
                self._clear_stall()
                return bonus
            if forward and moving and distance > math.dist(before, self.anchor):
                return 0.
        else:
            self.exit_ticks = 0
            self.exit_forward = 0.

        # Purposeful microsteps can confirm an exit without incurring a cost.
        if approaching:
            return 0.
        previous_cost = self._cost(self.penalty_ticks)
        self.penalty_ticks += ticks
        return previous_cost - self._cost(self.penalty_ticks)
