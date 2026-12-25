"""Continue a search across uncertain sightings. A wolf box isn't a steering command."""
from active_hunt import ActiveHunter, Vision, snapshot
import math
import cv2


class ChaseHunter(ActiveHunter):
    def __init__(self, vision=None):
        self.detector = vision or Vision()
        super().__init__(self.select)
        self.origin = None
        self.until = -1

    def select(self, im):
        candidates = self.detector(im)
        accepted = []
        for d in candidates:
            if d['wolf'] >= .5 or (d['crop_wolf'] > .92 and d['wolf'] > .12):
                # Never offer a wolf proposal as prey. For a veto on *other*
                # proposals, require either two votes or strong objectness.
                if d['obj'] >= .61 or (d['obj'] >= .32 and d['crop_wolf'] >= .55):
                    accepted.append(d)
                else:
                    self.weak += 1
                continue
            # In an idle spell, only divert to strong or central prey.
            if self.now < self.until and self.now-self.last > 12:
                if d['score'] < .74 and abs(d['cx']-64)>9:
                    continue
            accepted.append(d)
        return accepted

    def choose(self, obs, t):
        self.now = t
        self.weak = 0
        state = snapshot(obs)
        pos = state['x'],state['z']
        if self.origin is None or math.dist(self.origin,pos)>1.8:
            self.origin,self.since = pos,t
        if t-self.since >= 100 and t-self.hit > 48 and self.pending is None:
            self.until = t+96
            self.since = t
            if self.roam.heading is not None:
                self.roam.failed.append((pos,self.roam.heading))
            self.roam.reset()
        row, motion = super().choose(obs,t)
        row['ignored_wolf_boxes'] = self.weak
        row['relocating'] = t < self.until
        if row['action']=='avoid_wolf':
            # Continue the scan or route. No attack, even if the crosshair
            # contains both a wolf and a proposed prey. Damage still overrides.
            self.roam.watch(t,state,0,0.)
            low = cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            row,motion = self.roam.step(low,state,row)
            row['wolf_skip'] = True
        elif row['action']=='reacquire' and self.count==1 and t-self.last_attack>16:
            # An unsupported single-frame sighting shouldn't stop travel twice.
            self.clear()
            self.roam.watch(t,state,0,0.)
            low = cv2.resize(obs['pov'],(64,64),interpolation=cv2.INTER_AREA)
            row,motion = self.roam.step(low,state,row)
            row['single_frame'] = True
        elif row['action'] in ('approach','pickup','pursue') and t-self.hit<=32:
            # Close quickly after knockback, including one-block uphill steps.
            if -45 < state['pitch'] < 42 and motion['forward']:
                row['walk_ticks'] = 4
                if self.stuck or state['pitch'] < -12:
                    motion['jump'] = 1
                row['chase'] = True
        return row,motion
