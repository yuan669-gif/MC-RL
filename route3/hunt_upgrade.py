"""Hunt-only adapters for the frozen 128px joint controller.

The existing visual detector, reach / wolf checks, ledge guard, inventory
and attack timing stay in charge. No world ID or privileged sensor inputs.
"""
import math
from collections import Counter

import numpy as np


def transient_heat(frame, age, box=None):
    """Only excuse new red at a recent swing or distant pumpkin-like texture.

    Called on a raw frame. Uncertain, mixed, near-ground and yellow/orange
    hazards retain the existing safety action.
    """
    r, g, b = frame.astype(np.int16).transpose(2, 0, 1)
    hot = (r > 180) & (g > 50) & (g < 190) & (r*10 > g*13) & (b < 60)
    orange = (r >= 170) & (g > 45) & (g < .63*r) & (b < .32*r)
    active = hot | orange
    if not active[50:].any() or ((r > 227) & (g > 75) & (g > b+35) & (b < 100))[44:].any():
        return None
    if 0 < age <= 10 and box is not None:
        red = (r > g+60) & (r > b+62) & (abs(g-b) < 30) & (r > 1.95*g) & (r > 90)
        x, y, u, v = map(int, box)
        around = red[max(0,y-26):v+26, max(0,x-26):u+26]
        # Do not excuse a simultaneous pool, fire overlay, or entire red screen.
        if (around.sum() >= 60 and red.sum() < 4600 and
                (active & ~red).sum() < 5 and (active & red).sum() >= 8):
            return 'contact'
    near = active[90:]
    if near.any() or not 12 <= hot.sum() <= 340:
        return None
    # Distant orange blocks above a clearly grassy approach. In particular
    # this can never excuse the same block once it reaches the lower field.
    green = (g > 1.12*r) & (g > 1.3*b)
    if (green[88:,32:96].mean() > .75 and not active[:48].any()
            and ((r <= 220) & (g >= 96) & (g > b+67))[hot].mean() > .96
            and (g[active] < 79).sum() < 4):
        return 'distant_crop'
    return None


def distractor(frame, d):
    """Return a veto reason, never a positive prey or hit classification."""
    if d.get('wolf', 0) >= .5 or (d.get('crop_wolf', 0) > .92 and d.get('wolf', 0) > .12):
        return None
    x,y,u,v = d['box']
    dx,dy = .1*(u-x), .1*(v-y)
    crop = frame[max(0,int(y+dy)):int(v-dy)+1,max(0,int(x+dx)):int(u-dx)+1]
    if crop.size < 64*3:
        return None
    r,g,b = crop.astype(np.int16).transpose(2,0,1)
    pale = ((np.ptp(crop,axis=2) < 26) & (r > 96)).mean()
    pink = ((r > g+24) & (abs(g-b) < 15) & (r > 75)).mean()
    if pale > .21 or pink > .15:
        return None
    # The dark coat has deeper blacks and less neutral brown than cowhide.
    russet = ((r > 1.22*g) & (g > 1.50*b) & (r >= 2.35*b)).mean()
    black = ((r >= g) & (r < 30) & (g < 25) & (b < 23)).mean()
    timber = ((r > 80) & (r > 1.15*g) & (g > 1.3*b)).mean()
    if d['kind']=='cow' and russet > .26 and black > .08 and timber < .09:
        return 'dark_coat'
    brown = ((r > 1.15*g) & (g > 1.30*b) & (r > 25)).mean()
    if brown > .34 and timber > .10 and pale < .17:
        return 'timber'
    return None


def drop_pixel(frame, pitch):
    """Look for a small, two-tone red item on the ground after contact.

    A hint may steer a short collection pass but never issues a swing.
    """
    r,g,b = frame.astype(np.int16).transpose(2,0,1)
    pixels = (r > g+25) & (r > b+25) & (abs(g-b) < 12) & (r > 1.4*g) & (g < 90)
    horizon = int(64 - 32*math.tan(math.radians(max(-60,min(60,pitch)))))
    pixels[:max(38,horizon)] = False
    if not 8 <= pixels.sum() <= 340:
        return None
    # Associate small dark-red outlines with a brighter centre. Filtering
    # on hue alone easily latches on to wood, living pigs and flowers.
    y,x = np.nonzero(pixels)
    vals = r[y,x]
    dark = vals < 114
    light = vals >= 122
    if dark.sum() < 3 or light.sum() < 2:
        return None
    neighbours = (abs(x[:,None]-x[None,:]) <= 7) & (abs(y[:,None]-y[None,:]) <= 7)
    ok = ((neighbours[:,dark].sum(1) >= 3) & (neighbours[:,light].sum(1) >= 2)
          & (neighbours.sum(1) >= 8))
    if not ok.any():
        return None
    group = neighbours[np.argmax(neighbours.sum(1)*ok)]
    cx,cy = float(x[group].mean()),float(y[group].mean())
    # Large pink swaths around an otherwise small red cluster are live
    # targets or damage animation. Leave tracking to the original controller.
    patch = np.s_[max(0,int(cy)-11):int(cy)+12,max(0,int(cx)-11):int(cx)+12]
    if ((r[patch] > g[patch]+25) & (abs(g[patch]-b[patch]) < 16)).mean() > .54:
        return None
    return cx,cy


class HuntUpgrade:
    def __init__(self, day):
        self.day = day
        self.h = day.h
        self.agent = day.h.agent
        self.stats = Counter()
        self.heat_tick = self.contact = self.last_drop = self.last_live = -1000
        self.last_box = None
        self.pass_until = -1
        self._reflex = day.safety.reflex
        self._heat = day.safety.detect_heat
        self._detect = self.h.detect
        self._choose = self.h.choose
        self._track = self.agent.drop_search
        self.rejects = []
        self.skip_heat = False
        day.safety.reflex = self.reflex
        day.safety.detect_heat = self.detect_heat
        # Unarmed travel and the armed hunter have separate low-res guards.
        for guard in (day.hazard, self.agent.hazard):
            guard.hazard = self.inner_guard(guard)
        self.h.detect = self.agent.detector = self.detect
        self.h.choose = self.choose
        self.agent.drop_search = self.track

    def inner_guard(self, guard):
        original = guard.hazard
        def check(frame, state, tick, probe):
            if self.heat_tick == tick and not guard.escape and self.day.phase == 'hunt':
                probe['heat_exception'] = self.exception
                return None
            return original(frame,state,tick,probe)
        return check

    def detect_heat(self, frame):
        return False if self.skip_heat else self._heat(frame)

    def reflex(self, frame, s, t, hunt):
        if (hunt and s['air'] == 300 and s['life'] >= 10 and
                (self.day.safety.hp is None or s['life'] >= self.day.safety.hp)):
            age = t - self.agent.last_attack
            reason = transient_heat(frame,age,self.last_box)
            if reason:
                self.skip_heat = True
                self.heat_tick, self.exception = t, reason
                self.stats[reason] += 1
        try:
            # All other reflexes, including avoidance of existing hazards,
            # fleeing damage and landing brakes, run unchanged.
            return self._reflex(frame,s,t,hunt)
        finally:
            self.skip_heat = False

    def detect(self, image):
        self.rejects = []
        keep = []
        for d in self._detect(image):
            why = distractor(image,d)
            if why:
                self.stats[why] += 1
                self.rejects.append(why)
            else:
                keep.append(d)
        return keep

    def choose(self, obs, t):
        self.rejects = []
        row, motion = self._choose(obs,t)
        if row['action'] == 'attempt':
            self.last_box = tuple(row['target']['box'])
        if self.rejects:
            row['distractors'] = self.rejects
        return row,motion

    def track(self, a, s, t, row, options, move):
        if s['meat']:
            self.pass_until=-1
            return move('meat_secured')
        if row.get('feedback') == 'flash':
            self.contact = t
            self.contact_pos = s['x'],s['z']
            self.pass_until = -1
            self.last_drop = -1000
        hint=row.get('track_hint')
        if options or hint:
            self.last_live=t
            self.pass_until=self.last_drop=-1000
        # Live evidence preempts both the item detector and blind collection.
        # Preserve the underlying tracker for species votes and wolf vetoes.
        if options or hint or t-self.last_live<12:
            result=self._track(a,s,t,row,options,move)
            if result and result[0]['action'] in ('collect_pass','pickup','drop_search','drop_wait'):
                self.stats['pickup_veto']+=1
                a.last_move=None
                row.pop('walk_ticks',None)
                if options:return None
                return move('hold_track')
            return result
        if (not 12 <= t-self.contact <= 112 or row.get('hurt') or s['meat'] or
                row.get('pack_risk') or self.h.check.wolves or a.pending is not None or
                s['air'] < 300 or a.stuck >= 2 or s['pitch'] > 57 or
                math.dist(self.contact_pos,(s['x'],s['z'])) > 5.5):
            self.pass_until = -1
            return self._track(a,s,t,row,options,move)
        spot = drop_pixel(self.h.view,s['pitch'])
        if spot:
            if self.last_drop < 0:
                self.pass_until = t+36
            self.last_drop = t
            self.drop_yaw = s['yaw'] + math.degrees(math.atan((spot[0]-64)/32))
            row['drop_hint'] = spot
        if t <= self.pass_until and t-self.last_drop <= 8:
            turn = (self.drop_yaw-s['yaw']+180)%360-180
            if abs(turn) < 72:
                self.stats['collect_item'] += 1
                return move('collect_item', .72*turn, .55*(22-s['pitch']),
                            3 if abs(turn)<24 else 0, jump=int(a.stuck and abs(turn)<16))
        return self._track(a,s,t,row,options,move)


def install_hunt(day):
    """Call once after the normal controller has created its safety and hunter."""
    if not hasattr(day,'hunt_upgrade'):
        day.hunt_upgrade = HuntUpgrade(day)
    return day.hunt_upgrade
