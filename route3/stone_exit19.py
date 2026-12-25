"""Restricted escape from stone at spawn, with normal footing and hazard logic."""
import math

class Trap:
    def __init__(self):
        self.start=None
        self.sectors=set()
        self.since=None
        self.closed=False
        self.events=[]
        self.last=None
    def check(self,t,s,phase):
        pos=s['x'],s['z']
        if self.start is None:self.start=pos
        dist=math.dist(self.start,pos)
        if self.last is not None and s['life']<self.last:self.closed=True
        self.last=s['life']
        if phase!='explore' or s['life']<=10 or s['air']<300:self.closed=True
        if self.since is None:
            if dist>.7 or t>240:self.closed=True
        elif not self.closed and (dist>6 or t-self.since>=360 or s['sky']>.5 and dist>1):
            self.closed=True
            self.events.append([t,'end',dist])
        return not self.closed and self.since is not None
    def record(self,t,s,name,row):
        if self.closed or name!='avoid_stone' or (row or {}).get('blocked_action')!='explore':return
        self.sectors.add(round(s['yaw']/90)%4)
        if len(self.sectors)==4 and t>=40 and s['sky']<.5:
            self.since=t
            self.events.append([t,'stone_spawn'])

def attach(base):
    from landing_guard import landing
    terrain=next(c for c in base.__mro__ if c.__name__=='TerrainDay' and c.__module__=='landing_guard')
    class Variant(base):
        def __init__(self):
            super().__init__()
            self.trap=Trap()
        def act(self,obs,env,t,s):
            if self.trap.check(t,s,self.phase):
                # Skip only the outer stone veto. The normal safety controller
                # and footing inspect the same obs before issuing any movement.
                self.terrain_turn=None
                a,n,r=super(terrain,self).act(obs,env,t,s)
                if self.safety.detect_heat(obs['pov']):
                    self.trap.closed=True
                if landing(obs['pov'],s['pitch'],self.phase,a):
                    if n=='explore' and not self.trap.closed:
                        a.update(sprint=0,sneak=1)
                        return a,'stone_exit',dict(r or {},sent_sprint=False)
                    a.update(forward=0,back=0,left=0,right=0,sprint=0,jump=0,sneak=1)
                    return a,'stone_exit_stop',dict(r or {},blocked_action=n)
                return a,n,r
            a,n,r=super().act(obs,env,t,s)
            self.trap.record(t,s,n,r)
            return a,n,r
        def summary(self,t,s):
            return dict(super().summary(t,s),stone_spawn=self.trap.events)
    return Variant

if __name__=='__main__':
    for sky,dx,expected in [(0,0,True),(1,0,False),(0,1,False)]:
        p=Trap()
        s=dict(x=0,z=0,sky=sky,life=20,air=300)
        for i in range(4):
            s.update(x=dx if i else 0,yaw=i*90)
            assert not p.check(i*20,s,'explore')
            p.record(i*20,s,'avoid_stone',dict(blocked_action='explore'))
        assert p.check(61,s,'explore')==expected
        assert not p.check(421,s,'explore')
    print('PASS stone spawn eligibility and timeout')

