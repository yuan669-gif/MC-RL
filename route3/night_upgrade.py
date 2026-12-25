"""Optional guards for a Night instance. Uses RGB, position and inventory only.

Install once in the controller constructor with upgrade_night(self.night).
Calling night.remember_ground(t, s) in daylight supplies return bearings for
water recovery. No navigation coordinates are stored between episodes.
"""
from collections import Counter, deque
import math

import numpy as np


def horizontal(s):
    return s['x'], s['z']


def angle(turn):
    return (turn + 180) % 360 - 180


def face(s, dest):
    return math.degrees(math.atan2(s['x'] - dest[0], dest[1] - s['z']))


def camera(s, yaw, pitch):
    return np.clip([pitch - s['pitch'], angle(yaw - s['yaw'])], -30, 30).astype('f')


def flat(s):
    return s['air'] >= 300 and abs(s['y'] - round(s['y'])) < .005


def centered(s):
    return all(.32 <= v % 1 <= .68 for v in horizontal(s))


def supports(s):
    """Every tile possibly under a 0.6-wide footprint, closest first."""
    x, z = horizontal(s)
    xs = {math.floor(x + dx) + .5 for dx in (-.301, .301)}
    zs = {math.floor(z + dz) + .5 for dz in (-.301, .301)}
    return sorted(((a,b) for a in xs for b in zs),
                  key=lambda p: (math.dist((x,z), p), p))


def water_ahead(im):
    r,g,b = im[72:123,20:108].astype('f').transpose(2,0,1)
    return bool(((b>80) & (b>g*1.38) & (b>r*1.5)).mean() > .22)


def opening(im):
    # Only inspect the upward view just after placement. Blue sky on one
    # side can remain visible even when the block directly above hides it.
    r,g,b = im.astype('f').transpose(2,0,1)
    return bool(((b>195) & (g>120) & (b>1.25*r) & (b>g*1.075)).mean() > .012)


class NightRecovery:
    """Mixin that preserves the installed Night policy, counters and outputs."""

    def init_guards(self):
        self.adaptive = True
        self.fusion = False
        self.guard_counts = Counter()
        self.repairs = []
        self.dry = deque(maxlen=40)
        self.ground_y = self.previous_life = self.observed_at = None
        self.stable = self.site_seals = self.site_attempts = self.site_depth = 0
        self.align = self.travel = None
        self.align_after = self.next_repair = self.shore_after = 0
        self.hurt_at = -1000
        self.cover_checked = False
        self.reset_budget = 3

    def remember_ground(self, t, s):
        self.stable = self.stable+1 if flat(s) and self.ground_y == s['y'] else 0
        self.ground_y = s['y']
        pos = horizontal(s)
        if self.stable >= 2 and not self.travel and (
                not self.dry or math.dist(pos, self.dry[-1][0]) > 1.2):
            self.dry.append((pos,s['y']))

    def observe(self, t, s):
        if self.observed_at == t:
            return
        self.observed_at = t
        if self.previous_life is not None and s['life'] < self.previous_life:
            self.hurt_at = t
        self.previous_life = s['life']
        # A placement at a previous site must never confirm a new shelter.
        self.mem.sealed -= self.site_seals
        try:
            super().observe(t,s)
        finally:
            self.mem.sealed += self.site_seals
        self.site_depth = max(self.max_depth,self.site_depth)

    def restart(self, t, s, reason):
        self.repairs.append(dict(tick=t, reason=reason, depth=self.depth,
                                 old_site_attempts=self.seal_tries-self.site_attempts))
        self.queue.clear()
        self.anchor = self.align = None
        self.depth = self.max_depth = self.closed_ticks = self.wall_tries = 0
        self.retry_after = self.pauses = 0
        self.site_seals = self.mem.sealed
        self.site_attempts = self.seal_tries
        self.last_progress = self.align_after = t
        self.next_repair = t+350

    def decide(self, obs, s, t):
        # Night includes an optional idle action while pauses < 2. Bound it
        # before inference, so logged masks, model choices and actions agree.
        # Keep the genuine dig vs. seal and equip vs. dig choices available.
        if self.pauses or t >= 11900 or t-self.hurt_at < 120 or (
                self.depth >= 2 and (s['dirt'] or s['cobblestone'])):
            self.pauses = 2
        return super().decide(obs,s,t)

    def correction(self, s, t):
        """Return one crouched movement, or None to hand back to Night."""
        if t < self.align_after or not flat(s):
            return
        pos = horizontal(s)
        if self.align is None:
            if centered(s):
                return
            self.align = dict(start=t, targets=supports(s), last=pos, forward=False, stuck=0)
        plan = self.align
        moved = math.dist(pos,plan['last'])
        plan['last'] = pos
        if centered(s):
            if moved > .015:
                plan['forward'] = False
                return dict(sneak=1)
            self.align = None
            return
        # A crouching player cannot cross a gap. Try another tile already
        # under the body instead of releasing sneak on the edge.
        plan['stuck'] = plan['stuck']+1 if plan['forward'] and moved < .008 else 0
        if plan['stuck'] >= 5:
            plan['targets'].pop(0)
            plan['stuck'] = 0
        if not plan['targets'] or t-plan['start'] >= 44:
            self.align = None
            self.align_after = t+116
            self.guard_counts['center_timeout'] += 1
            return
        cam = camera(s,face(s,plan['targets'][0]),s['pitch'])
        plan['forward'] = abs(cam[1]) < 7
        return dict(sneak=1,camera=cam,forward=int(plan['forward']))

    def begin_escape(self, t, s, swim):
        pos = horizontal(s)
        target = next((p for p,y in reversed(self.dry)
                       if 1.6 < math.dist(pos,p) < 36 and y >= s['y']-1),None)
        yaw = face(s,target) if target else s['yaw']+180
        self.travel = dict(swim=swim, yaw=yaw, start=t, check=t, origin=pos,
                           last=pos, turns=0, dry=0, height=s['y'])
        self.restart(t,s,'swim_to_land' if swim else 'leave_shore')
        self.shore_after = t+500

    def escape(self, s, t):
        plan = self.travel
        pos = horizontal(s)
        if s['air'] < 300:
            plan['swim'] = True
        if plan['swim']:
            # A full air bar for a single tick at the waterline does not
            # mean it is safe to resume digging. Keep jumping until ashore.
            plan['dry'] = plan['dry']+1 if flat(s) and s['y']==plan['height'] else 0
            plan['height'] = s['y']
            if plan['dry'] >= 4:
                plan.update(swim=False,start=t,origin=pos,check=t,last=pos)
            elif flat(s):
                return dict(sneak=1)
        if not plan['swim'] and (math.dist(plan['origin'],pos) >= 2.1 or t-plan['start'] >= 64):
            self.travel = None
            self.align = None
            self.last_progress = t
            return dict(sneak=1)
        if t-plan['check'] >= 28:
            if math.dist(pos,plan['last']) < .45:
                plan['turns'] += 1
                plan['yaw'] += (90 if plan['turns']%4 else 135)
            plan.update(last=pos,check=t)
        cam = camera(s,plan['yaw'],-9 if plan['swim'] else 15)
        return dict(camera=cam,forward=int(abs(cam[1])<12),jump=int(plan['swim']),
                    sneak=int(not plan['swim']))

    def act(self, obs, env, t, s):
        self.observe(t,s)
        if self.seal_request:
            return super().act(obs,env,t,s)

        def send(label,keys):
            a = env.action_space.no_op()
            a.update(keys)
            self.guard_counts[label] += 1
            detail = dict(depth=self.depth, guard=label) if (
                t%4 == 0 or self.guard_counts[label]==1) else None
            return a,label,detail

        if self.travel is None:
            if s['air'] < 300:
                self.begin_escape(t,s,True)
            elif (not self.anchor and not self.queue and t>=self.shore_after
                  and flat(s) and abs(s['pitch']) < 35 and s['sky']>.5
                  and water_ahead(obs['pov'])):
                self.begin_escape(t,s,False)
        if self.travel is not None:
            return send('refuge_escape',self.escape(s,t))

        if self.closed_ticks:
            if t==self.hurt_at and t>=self.next_repair and self.reset_budget:
                self.reset_budget -= 1
                self.restart(t,s,'hurt_under_cover')
            elif (not self.cover_checked and self.closed_ticks==1 and t<11800
                  and s['pitch'] < -35 and opening(obs['pov'])):
                self.cover_checked = True
                self.guard_counts['visible_gap'] += 1
                # A wide, off-center trench is not a sealed single column.
                # Only try a deeper chamber when there's time and material.
                if (not centered(s) and s['dirt']+s['cobblestone']>=3
                        and s['wooden_pickaxe'] and flat(s) and self.reset_budget):
                    self.reset_budget -= 1
                    self.restart(t,s,'side_opening')
            if self.closed_ticks:
                return super().act(obs,env,t,s)

        # Rescue after a bounded set of placement retries or a shallow pit
        # in which a misaligned player cannot descend. Avoid unlimited shafts.
        if not self.queue and self.anchor and t>=self.next_repair and self.reset_budget:
            failed = self.seal_tries-self.site_attempts >= 12
            stalled = t-self.last_progress>=320 and self.depth<2
            no_block = self.wall_tries>=4 and not (s['dirt'] or s['cobblestone'])
            if flat(s) and (failed or stalled or no_block):
                self.reset_budget -= 1
                self.restart(t,s,'failed_faces' if failed else 'blocked_shaft')
                if stalled and centered(s):
                    # Keep the attack on a hard block continuous, for example
                    # when the last wooden pickaxe has just broken.
                    self.align_after = t+120

        if not self.queue and self.depth < 3:
            keys = self.correction(s,t)
            if keys:
                return send('refuge_center',keys)
        return super().act(obs,env,t,s)

    def summary(self):
        data = super().summary()
        data.update(depth=self.site_depth, repairs=self.repairs, guards=dict(self.guard_counts))
        return data


def upgrade_night(night):
    """Install on an unstarted Night instance without a second network load."""
    if isinstance(night,NightRecovery):
        return night
    if night.since is not None:
        raise ValueError('Install the night guards before the first shelter action')
    night.__class__ = type('GuardedNight',(NightRecovery,type(night)),{})
    night.init_guards()
    return night
