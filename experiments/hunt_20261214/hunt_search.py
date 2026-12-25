"""Observation-only candidate checks and bounded relocation for the hunting probe."""
from collections import deque
import math
import numpy as np
from vegetation import vegetation
from wood_exploration import Exploration, lava_pixels
from wood_shore_escape import shore_features


def background(im, x, y):
    reason = vegetation(im, x, y)
    if reason or x < 0 or y < 0:
        return reason
    patch = im[max(0,y-9):y+10, max(0,x-9):x+10].astype(np.int16)
    r, g, b = patch.transpose(2,0,1)
    # Preserve neutral fleece, dark hides, white markings and pink skin.
    if (np.ptp(patch, axis=2) < 18).mean() > .065 or ((r>g+18)&(b>g-14)).mean() > .045:
        return ''
    grass = (g>1.05*r)&(g>1.2*b)
    sand = (r>=g)&(g>b+15)&(r<g+22)&(g>115)
    dirt = (r>g+12)&(g>b+9)&(g<135)
    ground = sand|dirt|grass
    # Distant animals can occupy only a few pixels. Require terrain at
    # the actual detector peak, not just in the surrounding field.
    soil = sand | (dirt & (b*2>g))
    if soil[min(9,y),min(9,x)] and ground.mean() >= .925:
        if sand.mean() > .22:
            return 'sand'
        if dirt.mean() > .24 and grass.mean() > .22:
            return 'dirt'
    return ''


class FlashCheck(Exploration):
    last_attempt = -100

    def hazard(self, frame, state, tick, probe):
        if (not self.escape and tick-self.last_attempt == 4 and state['air'] == 300
                and lava_pixels(frame) >= 10):
            r,g,b = frame[30:60,16:48].astype(np.float32).transpose(2,0,1)
            orange = (r>=170)&(g>45)&(g<.63*r)&(b<.32*r)&(g>b+20)
            if not orange.any():
                probe['flash_pixels'] = lava_pixels(frame)
                return None
        return super().hazard(frame, state, tick, probe)


def angle(d):
    return (d+180)%360-180


class Relocate:
    def survey_bonus(self,frame,pos,yaw):
        return 0.

    """After a dry spell, finish a scan and move away from recently visited positions."""
    def __init__(self):
        self.last_good = 0
        self.previous = None
        self.visited = deque(maxlen=18)
        self.failed = deque(maxlen=4)
        self.active = False
        self.moves = 0

    def watch(self, tick, state, x, confidence):
        pos = state['x'], state['z']
        if not self.visited or math.dist(pos,self.visited[-1])>=4:
            self.visited.append(pos)
        bearing = state['yaw'] + math.degrees(math.atan((x-63.5)/30))
        linked = self.previous is not None and abs(angle(bearing-self.previous))<25
        self.previous = bearing if confidence>=.45 else None
        if confidence>=.76 or (linked and confidence>=.53):
            self.last_good = tick
            self.active = False
        if not self.active and tick-self.last_good>=144:
            self.active = True
            self.reset()

    def reset(self):
        self.scan = []
        self.heading = None
        self.last_pos = None
        self.moves = self.stuck = 0

    def step(self, frame, state, row):
        pos = state['x'], state['z']
        yaw, pitch = state['yaw'], state['pitch']
        water, _ = shore_features(frame)
        row['water'] = water
        def steer(action, turn, walk=False):
            row.update(action=action, blocked=self.stuck)
            camera = np.array([np.clip(8-pitch,-15,15),np.clip(turn,-30,30)],np.float32)/4
            return row, dict(camera=camera, forward=int(walk), jump=int(walk and self.stuck>0))

        if self.last_pos is not None:
            self.stuck = self.stuck+1 if math.dist(pos,self.last_pos)<.12 else 0
            self.last_pos = None
        if self.heading is not None and (self.stuck>=3 or self.moves>=18 or
                (water>.20 and abs(angle(self.heading-yaw))<18)):
            if self.moves<18:
                self.failed.append((pos,self.heading))
            self.reset()
        if self.heading is None:
            if abs(pitch-8)>5:
                return steer('level',0)
            r,g,b = frame.astype(float).transpose(2,0,1)
            grass = ((g>1.08*r)&(g>1.2*b)&(g>55))[34:52,16:48].mean()
            sky = ((b>r*1.15)&(b>g)&(b>155))[9:29,16:48].mean()
            wall = ((r>g*1.08)&(g>b*1.08) | (g<35))[19:35,19:45].mean()
            a = math.radians(yaw)
            dst = pos[0]-9*math.sin(a),pos[1]+9*math.cos(a)
            novelty = min(math.dist(dst,p) for p in self.visited)/9
            bad = any(math.dist(pos,p)<5 and abs(angle(yaw-h))<54 for p,h in self.failed)
            score = grass + .8*sky - 3*water - .65*wall + 1.1*novelty - 2*bad
            self.scan.append((score+self.survey_bonus(frame,pos,yaw),yaw))
            if len(self.scan)<12:
                return steer('survey',30)
            self.heading = max(self.scan,key=lambda p:p[0])[1]
            self.scan.clear()
        delta = angle(self.heading-yaw)
        if abs(delta)>16:
            return steer('turn',delta)
        if water>.20:
            self.failed.append((pos,self.heading))
            self.reset()
            return steer('avoid',30)
        self.last_pos = pos
        self.moves += 1
        return steer('explore',delta,True)
