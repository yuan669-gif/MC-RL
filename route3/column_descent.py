"""Descend a broad trunk using two neighbouring supports, from RGB and pose."""
import math
import numpy as np


def log_top(p):
    r,g,b=p.astype(float).transpose(2,0,1)
    return ((r>29)&(r>1.07*g)&(r<1.38*g)&(g>1.16*b)&(g<1.94*b)).mean()>.73


def footprint_clear(s,heading,pitch):
    """Do not clear a lower leaf that the 0.6-block footprint may overlap."""
    r=math.radians(heading)
    d=1.53/math.tan(math.radians(pitch))
    for axis,direction in [('x',-math.sin(r)),('z',math.cos(r))]:
        pos=s[axis]
        cell=math.floor(pos+direction*d)
        if pos+.31<cell or pos-.31>cell+1:
            return True
    return False


class SplitColumn:
    def __init__(self,s,heading):
        self.heading=heading
        self.axis,self.sign=('z',math.cos(math.radians(heading))) if round(heading/90)%2==0 else ('x',-math.sin(math.radians(heading)))
        self.edge=math.floor(s[self.axis])+(self.sign>0)
        self.y=s['y']
        self.phase='center'
        self.age=0
        self.levels=0
        self.history=[]
        self.reason=None
        self.retries=0
        self.holding=False

    def step(self,im,s,t,send):
        self.age+=1
        delta=((self.heading-s['yaw']+180)%360-180)
        offset=(self.edge-s[self.axis])*self.sign
        def stop(why):
            self.reason=why
            return send('end_descent')
        def enter(phase):
            self.phase=phase
            self.age=0
            self.holding=False
        def turn(target):
            return np.clip([target-s['pitch'],delta],-30,30).astype('f')
        if self.age>100:return stop('timeout_'+self.phase)
        if self.phase=='center':
            if abs(delta)>1 or s['pitch']<89.5:
                return send('face_seam',camera=turn(90))
            if abs(offset)>.105:
                return send('center_seam',forward=int(offset>0),back=int(offset<0))
            enter('both')
            return send('steady_seam')
        if abs(offset)>.19:return stop('drift')
        if self.phase=='settle':
            if self.age<9:return send('settle_column')
            if abs(self.y-s['y']-1)>.05:return stop('unexpected_landing')
            self.y=s['y']
            self.levels+=1
            self.retries=0
            self.history.append([t,self.y])
            enter('both')
        if abs(s['y']-self.y)>.04:
            if self.phase=='second':
                enter('settle')
                return send('settle_column',camera=turn(90))
            return stop('unexpected_motion')
        if self.phase in ('both','verify'):
            if s['pitch']<89.5 or abs(delta)>1:
                self.age=0
                return send('view_support',camera=turn(90))
            if self.age<4:return send('check_support')
            # At the seam, looking vertically down, each adjacent cell
            # occupies its own half of the image. Require distinct end faces.
            rear=im[70:79,59:69]
            front=im[50:59,59:69]
            if self.phase=='both':
                if not (log_top(rear) and log_top(front)):
                    if self.age<14:return send('wait_for_drop')
                    return stop('end_of_pair')
                self.start_logs=s['log']
                enter('first')
            else:
                # A lower block must be visible through the opening and the
                # original support must still be intact before cutting it.
                if log_top(im[47:51,60:68]):
                    # Same size as before the cut: crack animation cleared,
                    # but both original blocks are still at the same height.
                    if self.age<10:return send('wait_for_drop')
                    if self.retries:return stop('unchanged_support')
                    self.retries+=1
                    enter('both')
                    return send('retry_column')
                if not log_top(rear) or not log_top(im[55:62,60:68]):
                    if self.age<16:return send('wait_for_drop')
                    return stop('no_lower_support')
                self.heading+=180
                self.sign=-self.sign
                enter('second')
                return send('swap_support')
            return send('confirmed_pair')
        if abs(delta)>1 or abs(s['pitch']-74)>.5:
            return send('aim_column',camera=turn(74))
        if self.age>98:return stop('no_break')
        if self.phase=='first' and (self.age>=84 or self.age>=62 and s['log']>self.start_logs):
            enter('verify')
            return send('view_support',camera=turn(90))
        # A dropped item or the first cracks can occlude the end grain.
        # Check before pressing attack and preserve the hold until the cut.
        if not self.holding:
            if not log_top(im[61:67,61:67]):
                if self.age<14:return send('wait_for_drop')
                return stop('off_target')
            self.holding=True
            self.age=1
        return send('cut_'+self.phase+'_support',attack=1)
