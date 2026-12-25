"""Short-lived visual association after a visible damage flash, using RGB and pose only."""
import math

import cv2
import numpy as np


def colors(im):
    r,g,b = im.astype(np.int16).transpose(2,0,1)
    spread = np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)
    return dict(red=(r>g+60)&(r>b+62)&(abs(g-b)<30)&(r>1.95*g)&(r>90),
                pink=(r>g+24)&(abs(g-b)<15)&(r>75),
                pale=(spread<23)&(r>110),
                dark=(spread<15)&(r<42),
                brown=(r>g+5)&(r<95)&(g>=b)&(r-b<25))


def appearance(masks,x,y):
    window = np.s_[max(y-20,0):y+21,max(x-20,0):x+21]
    pink,pale,dark,brown = [int(masks[k][window].sum()) for k in ('pink','pale','dark','brown')]
    if pink>=45 and pink>pale*2:
        return 'pink'
    if brown>=45 and brown>.45*dark and pale>=10:
        return 'spotted'
    if dark>pale*2 and dark>=60:
        return 'dark'
    if pale>=50:
        return 'pale'
    return ''


def delta(angle):
    return (angle+180)%360-180


def offset(x):
    return math.degrees(math.atan((x-63.5)/30))


def find_patch(masks,kind,expected,limit):
    mask = (masks['brown']|masks['dark']) if kind=='spotted' else masks[kind]
    kernel = np.ones((3,3),np.uint8)
    binary = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    count,_,stats,centers = cv2.connectedComponentsWithStats(binary)
    options = []
    for j in range(1,count):
        x,y,w,h,area = map(int,stats[j])
        if area < {'red':32,'dark':60}.get(kind,14) or w<3 or h<3:
            continue
        if kind!='red' and (h>3.8*w or w>4.5*h or area>2800):
            continue
        cx,cy = map(float,centers[j])
        if kind!='red' and cy<10:
            continue
        # A narrow dark patch with no nearby white markings is often a shadow.
        if kind=='spotted' and not masks['pale'][max(0,y-5):y+h+5,max(0,x-5):x+w+5].any():
            continue
        distance = math.hypot(offset(cx)-expected[0],offset(cy)-expected[1])
        if distance<=limit:
            options.append((distance-4*math.log(min(area,600)),cx,cy,area))
    return min(options)[1:] if options else None


class TargetMemory:
    def __init__(self):
        self.pending = None
        self.until = -1
        self.last = -100

    def observe(self,im,row):
        t = row['tick']
        if row['action'] in ('equip','stop','retreat','avoid') or row.get('suppressed'):
            self.__init__()
            return None
        if not self.pending and self.until<t and row['action']!='attempt':
            return None
        masks = colors(im)
        red_count = int(masks['red'][28:100,28:100].sum())
        if self.pending:
            start,kind,base = self.pending
            if t-start>8:
                self.pending = None
            elif red_count>=base+55:
                self.pending = None
                self.kind = kind
                self.until = t+48
                self.hit = t
                self.last = t
                self.heading,self.pitch = row['yaw'],row['pitch']
                row['flash_gain'] = red_count-base
        point = None
        if t<=self.until and t-self.last<=12:
            expected = delta(self.heading-row['yaw']),self.pitch-row['pitch']
            if t-self.hit<=4:
                point = find_patch(masks,'red',(0.,0.),76)
            if point is None:
                point = find_patch(masks,self.kind,expected,43 if t-self.hit<=12 else 32)
            if point:
                x,y,area = point
                self.last = t
                self.heading = row['yaw']+offset(x)
                self.pitch = row['pitch']+offset(y)
                row['target'] = dict(x=round(x,2),y=round(y,2),area=area,
                                     look=self.kind,age=t-self.hit)
        return point

    def record(self,im,row):
        if row['action']=='attempt':
            masks = colors(im)
            kind = appearance(masks,*row['native_xy'])
            if kind:
                self.pending = row['tick'],kind,int(masks['red'][28:100,28:100].sum())

    def adjust(self,im,row,motion):
        point = self.observe(im,row)
        # Never override the hazard hold, water avoidance or a blocked move.
        if (point and row['action']!='flash_check' and row['air']==300
                and row.get('water',0)<.20 and row.get('blocked',0)<2):
            x,y,area = point
            dx,dy = offset(x),offset(y)
            nx,ny = row['native_xy']
            separation = math.hypot(offset(nx)-dx,offset(ny)-dy)
            # Keep original close-range actions on a consistent target.
            consistent = row['seen'] and separation<=(45 if area>=300 else 25)
            if not consistent or row['action'] in ('aim','follow','track_patch','reacquire','close_gap','approach','coast'):
                row['original_action'] = row['action']
                row['action'] = 'track_target'
                row.pop('walk_ticks',None)
                walk = abs(dx)<24 and area<650 and row['pitch']<42 and self.hit+4<row['tick']
                if walk and (area>200 or row['pitch']>23):
                    row['walk_ticks'] = 2
                turn = np.clip(.62*dx,-20,20)
                tilt = np.clip(.50*dy,max(-12,-45-row['pitch']),min(12,60-row['pitch']))
                motion = dict(camera=np.array([tilt,turn],np.float32)/4,forward=int(walk))
        self.record(im,row)
        return row,motion
