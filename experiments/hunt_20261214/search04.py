"""Bounded visual reacquisition. No extension of attack evidence."""
import math,cv2
from bark04 import BarkHunter
from cross04 import Track
from hunt_search import Relocate,angle,shore_features

class RangeSearch(Relocate):
    def __init__(self):
        super().__init__()
        self.contact=0
        self.anchor=None

    def step(self,frame,state,row):
        t=row['tick']
        pos=state['x'],state['z']
        if self.anchor is None:self.anchor=pos
        dry=t-self.contact>=160
        row['wide_search']=dry
        if dry and self.heading is None and len(self.scan)>=7 and abs(state['pitch']-8)<=5:
            # Prefer routes away from the last contact. Retain the parent's
            # water, wall, novelty and failed-heading penalties.
            def rate(pair):
                score,yaw=pair
                a=math.radians(yaw)
                dst=pos[0]-9*math.sin(a),pos[1]+9*math.cos(a)
                return score+.55*(math.dist(dst,self.anchor)-math.dist(pos,self.anchor))/9
            self.heading=max(self.scan,key=rate)[1]
            self.scan.clear()
        return super().step(frame,state,row)

class Remember(Track):
    memory=None

    def __call__(self,a,s,t,row,options,move):
        if self.memory is not None:
            stamp,bearing,elev,pos=self.memory
            age=t-stamp
            if (age>20 or t-a.last_attack<=48 or self.wolves or row.get('pack_risk')
                or row.get('hurt') or a.stuck>=2 or math.dist(pos,(s['x'],s['z']))>2.6):
                self.memory=None
            else:
                same=[x for x in options if abs(angle(s['yaw']+x[3]-bearing))<24
                      and abs(s['pitch']+x[4]-elev)<27]
                if same:
                    row['relinked']=age>4
                    options[:]=same
                else:
                    water,_=shore_features(cv2.resize(self.im,(64,64),interpolation=cv2.INTER_AREA))
                    dx=angle(bearing-s['yaw'])
                    if water<.20 and abs(dx)<50 and abs(s['pitch'])<45:
                        row.update(memory_age=age,old_heading=bearing,diversions=len(options))
                        walk=age<=12 and abs(dx)<21
                        sweep=(0,-9,10,-17,17)[age//4-1]
                        return move('search_track',dx+sweep,.6*(elev-s['pitch']),
                                    3 if walk else 0,jump=int(walk and (a.stuck or elev<-4)))
                    self.memory=None
        return super().__call__(a,s,t,row,options,move)

class SearchHunter(BarkHunter):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.agent.drop_search=self.check=Remember()
        self.agent.roam=RangeSearch()
        self.agent.roam.reset()

    def choose(self,obs,t):
        r,m=super().choose(obs,t)
        a=self.agent
        if r['action'] in ('aim','approach') and not r.get('wolf_boxes') and not r.get('hurt'):
            if r.get('track_depth',0)>=2 and not r['near'] and t-a.last_attack>48 and abs(a.elev)<30:
                self.check.memory=(t,a.lock,a.elev,a.pos)
            elif r['near']:self.check.memory=None
        elif r['action']!='search_track':
            self.check.memory=None
        if r['action']=='attempt' or r.get('feedback')=='flash':
            a.roam.contact=t
            a.roam.anchor=a.pos
        return r,m
