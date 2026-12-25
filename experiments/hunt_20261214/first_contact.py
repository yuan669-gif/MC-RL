"""Pre-contact continuity and shoreline veto. Only uses RGB and recorded agent pose."""
import math

import cv2
import numpy as np

from follow_target import delta, offset


def bank(im,x,y):
    if min(x,y)<0:
        return False
    r,g,b = im.astype(np.int16).transpose(2,0,1)
    water = (b>1.3*r)&(b>1.12*g)&(b>74)
    if water[55:120].mean()<.075:
        return False
    crop = np.s_[max(0,y-12):y+13,max(0,x-12):x+13]
    grass = (g>r*1.05)&(g>b*1.1)
    soil = (r>=g)&(g>b+9)
    pink = (r>g+20)&(abs(g-b)<13)
    grey = np.ptp(im,axis=2)<21
    return bool((water|grass|soil)[crop].mean()>.80 and grey[crop].mean()<.15
                and pink[crop].mean()<.04)


def fleece(im):
    # Large contiguous achromatic areas separate fleece from speckled bark.
    mask = ((np.ptp(im,axis=2)==0)&(im[:,:,0]>=95)).astype(np.uint8)
    core = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,_,stats,centers = cv2.connectedComponentsWithStats(core)
    for j in range(1,n):
        x,y,w,h,area = map(int,stats[j])
        if (area<36 or h>3*w or w>5*h or area<.30*w*h or y+h<34
                or y<2 or (area<100 and (h<5 or w<5))):
            continue
        u,v = map(float,centers[j])
        yield u,v,area,(x,y,x+w-1,y+h-1)


def separation(x,y,box):
    x0,y0,x1,y1 = box
    return math.hypot(max(x0-x,0,x-x1),max(y0-y,0,y-y1))


class Contact:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.support = -1000
        self.bearing = self.pitch = 0.
        self.links = 0

    def associate(self,im,row):
        tick = row['tick']
        nx,ny = row['native_xy']
        if tick-self.last>12 or tick-self.support>40:
            self.reset()
        candidates = []
        for x,y,area,box in fleece(im):
            distance = separation(nx,ny,box)
            evidence = row['seen'] and distance<=8
            if not self.links and not (evidence and row['predicted']=='sheep'):
                continue
            dx = delta(row['yaw']+offset(x)-self.bearing)
            dy = row['pitch']+offset(y)-self.pitch
            diff = math.hypot(dx,dy) if self.links else 0.
            if diff>50 or (diff>32 and area<200):
                continue
            if self.links<2 and not evidence:
                continue
            score = diff+.3*min(distance,30)-3*math.log(min(area,1200))
            candidates.append((score,x,y,area,box,evidence))
        if not candidates:
            return None
        _,x,y,area,box,evidence = min(candidates)
        if evidence:
            self.links+=1
            self.support=tick
        self.bearing = row['yaw']+offset(x)
        self.pitch = row['pitch']+offset(y)
        self.last=tick
        if self.links>=2:
            return dict(x=round(x,1),y=round(y,1),area=area,box=list(box),support=self.support)
        return None

    def adjust(self,im,row,motion):
        act = row['action']
        if (act in ('avoid','retreat','flash_check','stop','equip','collect','track_target')
                or 'target' in row or row.get('suppressed') or row['air']<300):
            self.reset()
            return row,motion
        x,y = row['native_xy']
        shore = row['seen'] and bank(im,x,y)
        # The face and the fleece can be several pixels apart at close range.
        if act=='attempt' and not shore:
            self.reset()
            return row,motion
        patch = self.associate(im,row)
        if patch:
            row['fleece'] = patch
            area,box = patch['area'],patch['box']
            # If the raw peak jumps to the trunk, steer back to the animal.
            # Only an unmodified detector decision can authorize an attempt.
            agrees = row['seen'] and separation(x,y,box)<=10
            if not shore and (area>=160 or not agrees) and row.get('blocked',0)<2 and row['water']<.2:
                dx,dy = offset(patch['x']),offset(patch['y'])
                row['pre_action'] = act
                row['action'] = 'center_fleece'
                row.pop('walk_ticks',None)
                turn = np.clip(.54*dx,-15,15)
                tilt = np.clip(.48*dy,max(-10,-45-row['pitch']),min(10,60-row['pitch']))
                walk = area<430 and abs(dx)<16 and abs(dy)<18 and agrees and not row['ready']
                if walk:
                    row['walk_ticks'] = 2
                return row,dict(camera=np.array([tilt,turn],np.float32)/4,forward=int(walk))
        if shore:
            row['bank'] = True
            row['pre_action'] = act
            row['action'] = 'leave_bank'
            row.pop('walk_ticks',None)
            return row,dict(camera=np.array([np.clip(8-row['pitch'],-12,12),30],np.float32)/4)
        return row,motion
