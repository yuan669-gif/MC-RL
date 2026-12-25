"""Track species on associated bearings; keep each new strike visually gated."""
from collections import deque,Counter
from active_hunt import angle
from close_hunt import DropSearch
from refined03 import VerifiedVision,refine,suspect

class NearVision(VerifiedVision):
    def __call__(self,im):
        # The smaller attack area also requires checking smaller wolf candidates.
        det=self.new(im)
        check=lambda d: d['w']*d['h']>=144 and (d['kind'] in ('chicken','sheep') or d['wolf']>.1 or d['crop_wolf']>.25)
        old=self.old(im) if any(check(d) for d in det) else []
        result=refine(im,det,old,strict=True)
        for d in result:
            if not check(d) or d['wolf']>=.5:continue
            alarm=any(w['wolf']>.7 and abs(w['cx']-d['cx'])<max(6,.4*d['w']) and
                      abs(w['cy']-d['cy'])<max(6,.4*d['h']) and max(d['crop_wolf'],w['crop_wolf'])>.22 for w in old)
            if alarm or d['crop_wolf']>.6 or (d['kind']=='chicken' and
                    (d['crop_wolf']>.32 or d['score']<.55)):
                d.update(wolf_raw=d['wolf'],wolf=1.,wolf_guard=True)
        return result

class Follow(DropSearch):
    def __init__(self):
        super().__init__()
        self.votes=deque(maxlen=6)
        self.kind=None
        self.seen=-100

    def __call__(self,a,s,t,row,options,move):
        hot=t-a.hit<=40
        recent=t-self.seen<=16
        if recent:
            for i,(rank,d,linked,dx,dy) in enumerate(options):
                if linked:
                    error=abs(angle(s['yaw']+dx-a.lock))+abs(s['pitch']+dy-a.elev)
                    rank+=.38*(d['kind']==self.kind)+.5*hot-.006*error
                    options[i]=(rank,d,linked,dx,dy)
        if hot and t-a.last<=12 and not row.get('pack_risk'):
            # Don't transfer a hit to an unrelated detection across the screen.
            options[:]=[x for x in options if x[2]]
        pickup=super().__call__(a,s,t,row,options,move)
        if pickup is not None:return pickup
        if not options:return
        _,d,linked,dx,dy=max(options,key=lambda x:x[0])
        if not linked or not recent:
            self.votes.clear()
            self.kind=None
        raw=d['kind']
        self.votes.append(raw)
        if self.kind is None:self.kind=raw
        # Brief flashes often cause an erroneous chicken prediction.
        if not hot:
            top,n=Counter(self.votes).most_common(1)[0]
            if n>=2 and n>len(self.votes)/2:self.kind=top
        d['observed_kind']=raw
        if self.kind!='chicken' or raw=='chicken':
            d['kind']=self.kind
        self.seen=t
        row['track_kind']=self.kind
        row['track_depth']=len(self.votes)
        row['locked_chase']=bool(hot and linked)

def follow_step(agent,obs,t):
    r,m=agent.choose(obs,t)
    if r.get('locked_chase') and r['action'] in ('aim','approach') and not r.get('wolf_conflict'):
        d=r['target']
        if abs(d['cx']-64)<14 and r['pitch']<67 and not r['near']:
            m['forward']=1
            m['jump']=int(agent.stuck>0 or r['pitch']<-10)
            r.update(action='approach',walk_ticks=4 if r['pitch']<50 else 2)
            agent.last_move=tuple(r['xyz'][::2])
        elif r['near'] and r['centered'] and t-agent.last_attack<16:
            # Do not walk through a target during sword cooldown.
            r.update(walk_ticks=0,action='aim')
            m.update(forward=0,jump=0)
            agent.last_move=None
    return r,m
