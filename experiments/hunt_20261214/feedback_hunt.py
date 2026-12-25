"""Keep local evidence about misses when a track breaks or changes class."""
from collections import deque
import math
import numpy as np


def suppress(memory, t, pos, sig, target):
    # Two missed swings can mean "out of reach". Keep strong animal
    # detections eligible for a closer approach, even after two misses.
    if sig[0] <= .54 and (target['score'] >= .66 or target['crop_prey'] >= .80):
        return False
    return memory.reject(t,pos,sig)


def appearance(im, box):
    x,y,u,v = box
    dx,dy = .18*(u-x),.18*(v-y)
    patch = im[int(y+dy):int(v-dy)+1,int(x+dx):int(u-dx)+1].astype(np.int32)
    r,g,b = patch.transpose(2,0,1)
    blue = ((b > 1.5*g) & (b > 1.6*r) & (b>90)).mean()
    bins = (r//48)*36+(g//48)*6+b//48
    hist = np.bincount(bins.ravel(), minlength=216)/max(1,patch.shape[0]*patch.shape[1])
    return float(blue),hist


def match(a,b):
    # A blue surface can change shade with depth and viewing angle.
    return min(a[0],b[0]) > .54 or np.minimum(a[1],b[1]).sum() >= .77


class MissMemory:
    def __init__(self):
        self.bank = deque(maxlen=16)

    def nearby(self,t,pos,signature):
        return [entry for entry in self.bank if 0 <= t-entry[0] <= 960 and
                math.dist(pos,entry[1]) <= 14 and match(signature,entry[2])]

    def reject(self,t,pos,signature):
        matches = self.nearby(t,pos,signature)
        # One whiff on plausible prey usually warrants a second, closer swing.
        # A saturated blue patch gets one probe before suppression.
        return len(matches) >= 2 or bool(matches and signature[0] > .54 and
                                          any(m[2][0]>.54 for m in matches))

    def record(self,t,pos,signature,outcome):
        if outcome=='no_flash':
            self.bank.append((t,pos,signature))
        elif outcome=='flash':
            self.bank = deque((e for e in self.bank if not match(signature,e[2])),maxlen=16)


def make_feedback_hunter(vision=None):
    from chase_hunt import ChaseHunter
    from active_hunt import snapshot,offset

    class FeedbackHunter(ChaseHunter):
        def __init__(self):
            super().__init__(vision)
            self.memory = MissMemory()
            self.sample = None

        def select(self,im):
            choices = super().select(im)
            if self.now-self.hit<=48:
                return choices
            result=[]
            for d in choices:
                # Keep wolf exclusion active even during suppression.
                if d['wolf']>=.50 or (d['crop_wolf']>.92 and d['wolf']>.12):
                    result.append(d)
                elif suppress(self.memory,self.now,self.pos,appearance(im,d['box']),d):
                    self.rejected+=1
                else:
                    result.append(d)
            return result

        def choose(self,obs,t):
            s = snapshot(obs)
            self.pos = s['x'],s['z']
            self.rejected = 0
            previous_hit = self.hit
            row,motion = super().choose(obs,t)
            row['memory_skips']=self.rejected
            # A wolf veto at the crosshair should not blacklist a different
            # off-axis prey. Turn toward it; attack requires a fresh clear frame.
            d=row.get('target')
            if (row.get('wolf_conflict') and row.get('wolf_skip') and d
                    and not row['centered'] and d['score']>=.68 and t-previous_hit<=32):
                if self.avoid and self.avoid[-1][0]==t+64:
                    self.avoid.pop()
                yaw=np.clip(.67*offset(d['cx']),-28,28)
                pitch=np.clip(.62*offset(d['cy']),-16,16)
                row.update(action='aim_clear',walk_ticks=0)
                motion=dict(camera=np.array([pitch,yaw],np.float32)/4,forward=0,attack=0)
            if 'feedback' in row and self.sample is not None:
                tick,pos,sig = self.sample
                assert tick==row['attempt_tick']
                self.memory.record(t,pos,sig,row['feedback'])
                self.sample=None
            if row['action']=='attempt':
                self.sample=(t,self.pos,appearance(obs['pov'],row['target']['box']))
            return row,motion

    return FeedbackHunter()
