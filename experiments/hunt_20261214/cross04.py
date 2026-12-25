"""Opt-in controller. The prior course runner and all weights stay frozen."""
import cv2, torch, numpy as np
from active_hunt import offset,angle
from fix04 import Recheck,wolf
from horizon04 import HorizonHunter
from hunt_probe import FOOD,RUN

def load_legacy():
    import mc_rl
    if str(FOOD/'mc_rl') not in mc_rl.__path__:mc_rl.__path__.append(str(FOOD/'mc_rl'))
    from mc_rl.hunt_local_species import load_species
    model,meta=load_species(RUN/'weights/visual.pt')
    return model.eval().requires_grad_(False),float(meta['threshold'])

def pink(im):
    r,g,b=im.astype(np.int16).transpose(2,0,1)
    return ((r>g+30)&(b>=g-12)&(b>65)&(r>110)).astype(np.uint8)

class Track(Recheck):
    pink_strike=-100

    def __call__(self,a,s,t,row,options,move):
        # Skin colour can steer only after a confirmed hit on a pink target.
        # Never turn a colour component into an attack proposal.
        if (0<t-a.hit<=(28 if self.wolves else 36) and 0<a.hit-self.pink_strike<=8 and
                not row.get('hurt') and not s['meat'] and
                (self.wolves or not any(x[2] for x in options))):
            n,_,stats,centers=cv2.connectedComponentsWithStats(pink(self.im))
            candidates=[]
            for j in range(1,n):
                size=int(stats[j,4])
                x,y=centers[j]
                dx,dy=offset(x),offset(y)
                err=abs(angle(s['yaw']+dx-a.lock))+abs(s['pitch']+dy-a.elev)
                if 45<=size<=4800 and err<92:
                    candidates.append((size/(20+err),dx,dy))
            if candidates:
                _,dx,dy=max(candidates)
                a.lock,a.elev=s['yaw']+dx,s['pitch']+dy
                self.bearing=a.lock
                a.last=t
                self.lost=None
                row['colour_alarm']=bool(self.wolves)
                return move('track_pink',.55*dx,.50*dy)
        # Only defer an existing veto. No alarm ever authorizes a strike.
        if self.wolves and 0<=t-a.hit<=32 and not row.get('hurt') and not s['meat']:
            near=[d for d in self.wolves if
                  (abs(d['cx']-64)<26 and abs(d['cy']-64)<30) or
                  (d['box'][0]-2<=64<=d['box'][2]+2 and d['box'][1]-2<=64<=d['box'][3]+2)]
            if near and self.alarm is not None and 12<=t-self.alarm<24 and t-a.hit<=24:
                # A low chicken score can masquerade as wolf=1. Keep real wolf
                # evidence on the original timeout and never advance on a veto.
                if all(d.get('wolf_guard') and d.get('wolf_raw',1)<.25 and
                       d['crop_wolf']<.5 for d in near):
                    dx=angle(a.lock-s['yaw'])
                    dy=a.elev-s['pitch']
                    if abs(dx)<35 and abs(dy)<40:
                        a.last=t
                        return move('hold_track',.4*dx,.35*dy)
        return super().__call__(a,s,t,row,options,move)

class CrossHunter(HorizonHunter):
    def __init__(self,vision=None,legacy=None):
        super().__init__(vision)
        self.agent.drop_search=self.check=Track()
        self.legacy,self.threshold=legacy or load_legacy()

    @torch.inference_mode()
    def detect(self,im):
        self.check.im=im
        out=[]
        heat=None
        for d in super().detect(im):
            if not wolf(d) and d['crop_prey']<.50:
                if heat is None:
                    low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
                    heat=self.legacy.scores(torch.from_numpy(low[None])).numpy()[0]
                x,y,u,v=d['box']
                d['legacy_peak']=float(heat[max(0,int(y/4)):int(v/4)+1,max(0,int(x/4)):int(u/4)+1].max())
                if d['legacy_peak']<self.threshold:
                    self.cross_reject+=1
                    continue
            out.append(d)
        return out

    def choose(self,obs,t):
        self.cross_reject=0
        row,m=super().choose(obs,t)
        if row['action']=='attempt':
            x,y,u,v=map(int,row['target']['box'])
            patch=pink(obs['pov'])[max(0,y):v,max(0,x):u]
            self.check.pink_strike=t if patch.sum()>=45 and patch.mean()>.16 else -100
        row['cross_reject']=self.cross_reject
        return row,m
