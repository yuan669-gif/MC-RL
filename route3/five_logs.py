"""One natural-spawn seed 11 pilot. Keep all weights, mining and shelter controls frozen."""
import random
import subprocess
import sys

import numpy as np
from joint_night import FullDay, ROOT, run, guard, torch


class FiveLogs(FullDay):
    log_target = 5
    grace = {3: 400, 4: 240}

    def __init__(self):
        super().__init__()
        self.wood.pick_target = 3
        self.log_ticks = {}
        self.losses = []

    def early_exit(self, phase, t, s):
        if phase not in ('explore', 'wood'):
            return super().early_exit(phase, t, s)
        count = int(s['log'])
        if count >= self.log_target:
            return 'materials_ready'
        if count in self.grace and t - self.log_ticks[count] >= self.grace[count]:
            return 'extra_log_timeout'

    def advance(self, t, s, placed):
        if self.phase in ('explore', 'wood'):
            for count in range(1, int(s['log']) + 1):
                self.log_ticks.setdefault(count, t)
        if self.phase == 'mine' and s['wooden_pickaxe'] < self.previous_picks:
            self.losses.append(dict(tick=t, left=int(s['wooden_pickaxe'])))
        return super().advance(t, s, placed)

    def summary(self, t, s):
        result = super().summary(t, s)
        # The two-pick runner calls 2->1 the first loss. Report all transitions.
        times = result['mining']['times']
        times.pop('first_loss', None)
        times.pop('reserve_active', None)
        result['mining']['losses'] = self.losses
        result.update(pilot='five_logs', grace=self.grace, log_ticks=self.log_ticks)
        return result


if __name__ == '__main__':
    folder = ROOT/'route3'/'five_logs01'
    if sys.argv[1:] == ['--worker']:
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        run(11, FiveLogs, folder)
    else:
        guard()
        folder.mkdir(exist_ok=False)
        print('START 11', flush=True)
        subprocess.run(['xvfb-run', '-a', sys.executable, '-B', '-u', __file__, '--worker'], check=True)
        guard()
        print('CLOSED 11', flush=True)
