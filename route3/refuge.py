"""Early shelter decision using only the agent's recent observations."""
from collections import deque
import math
import numpy as np


class Refuge:
    def __init__(self):
        self.samples=deque(maxlen=160)
        self.last_tree=-10000
        self.stable=0
        self.height=None
        self.evidence={}
        self.braking=None
        self.dry_places=deque(maxlen=32)
        self.seeking=False
        self.inspect=False
        self.yaw=None
        self.tried=set()
        self.goal=None
        self.align_since=None
        self.center_moves=deque(maxlen=5)
        self.retreat=None
        self.rejected=set()
        self.expired=False
        self.beach=deque(maxlen=48)
        self.coastal=False
        self.home=None
        self.bearing=None
        self.rays=[]
        self.scan_until=0
        self.tree_hits=0
        self.last_leg=None
        self.bad_bearing=None

    def observe(self,frame,s,t):
        if self.home is None:self.home=(s['x'],s['z'])
        # Sample before the wood policy chooses, including turns and water.
        if t%8==0 and abs(s['pitch'])<30:
            r,g,b=frame[40:113:2,::2].astype(np.float32).transpose(2,0,1)
            blue=((b>1.35*g)&(b>1.4*r)&(b>50)).mean()
            green=((g>1.24*r)&(g>1.4*b)&(g<115)).mean()
            self.samples.append((t,float(blue),float(green)))
            sand=((r>135)&(r>=g)&(b<.85*g)&(g>=.81*r)&(b>.48*g)).mean()
            self.beach.append(blue>.08 and sand>.12)
            if (not self.coastal and t>=192 and len(self.beach)>=16
                    and sum(self.beach)>.55*len(self.beach) and not s['log']
                    and t-self.last_tree>640 and not self.expired):
                self.coastal=True
                self.evidence['shore_detected']=t
        dry=s['air']>=300 and abs(s['y']-round(s['y']))<.005
        self.stable=self.stable+1 if dry and self.height==s['y'] else 0
        self.height=s['y']
        if (not self.seeking and t%8==0 and self.stable>=1 and s['sky']>.5
                and -10<=s['pitch']<30 and self.grass(frame[100:126,42:86])):
            pos=(s['x'],s['z'])
            if not self.dry_places or math.dist(pos,self.dry_places[-1])>1.4:
                self.dry_places.append(pos)

    @staticmethod
    def grass(patch):
        r,g,b=patch.astype(np.float32).transpose(2,0,1)
        return ((g>1.12*r)&(g>1.38*b)&(g>35)).mean()>.36

    def action(self,name,t):
        if name in ('chop','tree_step','cut_crown_log','collect_crown_log'):
            self.last_tree=t
            self.coastal=False

    def coast(self,frame,s,t,a):
        # Repeated water + sand is an instruction to search inland, not
        # to give up on wood. Survey from a standstill, in 30 degree steps.
        pos=s['x'],s['z']
        def turn(yaw,pitch=12):
            return np.clip([pitch-s['pitch'],(yaw-s['yaw']+180)%360-180],-30,30).astype('f')
        a.update(sneak=1)
        if s['air']<300 or (s['sky']<.5 and self.samples[-1][1]>.5):
            land=self.dry_places[-1] if self.dry_places else self.home
            yaw=math.degrees(math.atan2(pos[0]-land[0],land[1]-pos[1]))
            cam=turn(yaw,-6)
            a.update(sneak=0,jump=1,forward=int(abs(cam[1])<15),camera=cam)
            self.bearing=None
            self.rays.clear()
            return a,'surface',dict(land=land) if t%8==0 else None
        if self.last_leg is not None and t-self.last_leg[0]>=20:
            if math.dist(pos,self.last_leg[1])<.20:
                self.bad_bearing=self.bearing
                self.bearing=None
            self.last_leg=None
        if t>=self.scan_until or self.bearing is None:
            self.last_leg=None
            if not self.rays and abs(s['pitch']-12)>1:
                a.update(camera=turn(s['yaw']))
                return a,'coast_level',{}
            r,g,b=frame[48:116:2,36:92:2].astype('f').transpose(2,0,1)
            grass=((g>1.12*r)&(g>1.38*b)&(g>35)).mean()
            wet=((b>1.35*g)&(b>1.4*r)&(b>50)).mean()
            sand=((r>135)&(r>=g)&(b<.85*g)&(g>=.81*r)).mean()
            angle=math.radians(s['yaw'])
            ahead=pos[0]-6*math.sin(angle),pos[1]+6*math.cos(angle)
            gain=(math.dist(ahead,self.home)-math.dist(pos,self.home))/6
            avoid=self.bad_bearing is not None and abs((s['yaw']-self.bad_bearing+180)%360-180)<45
            score=3*grass-3*wet-.8*sand-2*avoid
            if t<1340 and s['dist']<32:score+=.75*gain
            if self.bearing is not None:score+=.30*math.cos(math.radians(s['yaw']-self.bearing))
            self.rays.append((float(score),s['yaw']))
            a.update(camera=turn(s['yaw']+30))
            if len(self.rays)==12:
                self.bearing=max(self.rays)[1]
                self.rays.clear()
                self.scan_until=t+82
                self.bad_bearing=None
            return a,'coast_scan',dict(score=float(score),bearing=self.bearing)
        cam=turn(self.bearing)
        go=abs(cam[1])<7
        if go and self.last_leg is None:self.last_leg=t,pos
        a.update(camera=cam,forward=int(go))
        return a,'coast_walk',dict(bearing=self.bearing) if t%4==0 else None

    def candidate(self,s,t):
        if (t<(1640 if self.coastal else 1760) or s['log'] or s['planks']
                or s['crafting_table'] or t-self.last_tree<640):
            return False
        recent=[p for p in self.samples if t-p[0]<=1600]
        if len(recent)<64:return False
        wet=sum(p[1]>.08 for p in recent)/len(recent)
        green=sum(p[2] for p in recent)/len(recent)
        # Prefer an earlier dry landing when surrounded by water. Do not
        # use a missing log alone to give up a delayed woodland approach.
        barren=self.coastal or (wet>=.48 and green<.30)
        sparse=t>=2020 and green<.12 and t-self.last_tree>1200
        self.evidence.update(samples=len(recent),water_views=wet,vegetation=green,
                             last_tree=self.last_tree,checked=t)
        return (barren or sparse) and self.stable>=2 and s['sky']>.5 and s['air']>=300

    def cancel(self):
        self.braking=self.yaw=self.align_since=self.goal=None
        self.center_moves.clear()
        self.retreat=None
        self.inspect=self.seeking=False

    def ready(self,s,t,blocked):
        if self.expired or blocked or s['log'] or s['air']<300:
            self.cancel()
            return False
        if not self.seeking:
            if not self.candidate(s,t):return False
            self.seeking=True
            self.evidence.update(search_start=t)
        if self.inspect and self.stable>=2:
            self.evidence.update(handoff=t)
            return True
        if t-self.evidence['search_start']>=420 or t>=2310:
            self.evidence.update(expired=t)
            self.expired=True
            self.coastal=False
            self.cancel()
        return False

    def prepare(self,frame,s,t,a):
        # Hold still and look vertically down. Sand cannot be placed by
        # seal_above, so seek an observed patch of grass if necessary.
        def look(pitch,yaw):
            return np.clip([pitch-s['pitch'],(yaw-s['yaw']+180)%360-180],-30,30).astype('f')
        a.update(sneak=1)
        here=s['x'],s['z']
        if self.retreat is not None:
            origin,until=self.retreat
            # Keep the camera fixed and sneak back onto the previous support.
            # Reinspect the new footprint before allowing any digging.
            if t<until and math.dist(origin,here)<.68:
                a.update(back=1)
                return a,'refuge_back',dict(origin=origin)
            self.retreat=self.braking=self.align_since=None
        if self.yaw is not None:
            heading,until,pos=self.yaw
            if t<until and math.dist(pos,(s['x'],s['z']))<1.8:
                cam=look(20,heading)
                a.update(camera=cam,forward=int(abs(cam[1])<8))
                return a,'refuge_soil',dict(heading=heading)
            if self.goal and math.dist(pos,(s['x'],s['z']))<.30:
                self.tried.add(self.goal)
            self.yaw=None
            self.braking=None
            self.align_since=None
        if self.braking is None:
            self.braking=(t,s['x'],s['z'])
        start,x,z=self.braking
        a.update(camera=look(90,s['yaw']))
        if abs(s['x']-x)+abs(s['z']-z)>.04:
            self.braking=(t,s['x'],s['z'])
        elif t-start>=5 and self.stable>=2 and s['pitch']>=87:
            patch=frame[53:75,53:75]
            r,g,b=patch.astype('f').mean((0,1))
            soil=self.grass(patch) or (r>1.12*g and g>1.16*b and r<177)
            self.evidence.update(soil=bool(soil),inspection=t)
            if soil or s['dirt'] or s['cobblestone'] or s['wooden_pickaxe']:
                dx,dz=.5-s['x']%1,.5-s['z']%1
                if max(abs(dx),abs(dz))<=.18:
                    self.inspect=True
                    return a,'refuge_ready',self.evidence.copy()
                # Center before handing off, then inspect again at rest.
                if self.align_since is None:self.align_since=t
                cell=math.floor(here[0]),math.floor(here[1])
                if t-self.align_since<36 and cell not in self.rejected:
                    cam=look(90,math.degrees(math.atan2(-dx,dz)))
                    forward=abs(cam[1])<6
                    moves=self.center_moves
                    if not forward or (moves and moves[-1][0]!=t-1):moves.clear()
                    if forward:
                        if len(moves)==moves.maxlen and math.dist(moves[0][1],here)<.025:
                            # A stable Y can also occur while overhanging an
                            # edge. Never relax the centering tolerance here.
                            self.rejected.add(cell)
                            moves.clear()
                            self.retreat=here,t+15
                            self.evidence['edge_retries']=len(self.rejected)
                            a.update(back=1)
                            return a,'refuge_back',dict(origin=here)
                        moves.append((t,here))
                    a.update(camera=cam,forward=int(forward))
                    return a,'refuge_center',dict(dx=dx,dz=dz)
            if not self.inspect:
                places=[p for p in self.dry_places if p not in self.tried and math.dist(here,p)>.75]
                if places:
                    goal=min(places,key=lambda p:math.dist(p,here))
                    self.goal=goal
                    heading=math.degrees(math.atan2(here[0]-goal[0],goal[1]-here[1]))
                    if math.dist(here,goal)<2.5:self.tried.add(goal)
                else:
                    self.goal=None
                    heading=s['yaw']+60
                self.yaw=heading,t+36,here
        return a,'refuge_brake',self.evidence.copy()
