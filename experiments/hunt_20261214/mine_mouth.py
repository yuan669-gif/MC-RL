"""Isolated training teacher. Never import this module from the student."""
import math
from mine_entry import Entry,check,sys,json,SEEDS,PREVIOUS,pilot,BLOCK_CODES,CODE_NAMES,grid_index,np,GRID_CELLS
from mouth_rules import inspect_mouth,DIR,check_rules

class Mouth(Entry):
    approach=None
    openings=None

    def descend(self,depth,g):
        down=super().descend(depth,g)
        return False if self.approach else down

    def bonus(self,i,depth,down,g):
        if self.approach and i==self.approach[1]:return 200
        return super().bonus(i,depth,down,g)

    def choose(self,s,p,t):
        pos=tuple(math.floor(s[k]) for k in 'xyz')
        g=p['grid']
        def cell(x,y,z):return int(g[grid_index(x,y,z)])
        below=self.base is not None and self.base-pos[1]>=2
        underground=below or cell(0,2,0) in self.solid
        self.openings=[inspect_mouth(cell,i,underground) for i in range(4)]
        if s['coal'] or s['torch'] or s['air']<300 or s['hand']!='wooden_pickaxe':
            self.approach=None
            return super().choose(s,p,t)
        if self.approach:
            origin,i,deadline=self.approach
            x,z=DIR[i]
            arrived=(origin[0]+x,origin[1],origin[2]+z)
            if t>=deadline or pos not in (origin,arrived) or (pos==origin and self.openings[i]!='coal'):
                self.bad[origin,i]=t+160
                self.approach=None
            elif pos==arrived and not any(cell(x,h,z)==6 for h in (0,1)):
                self.approach=None
        for i,kind in enumerate(self.openings):
            if kind=='normal':continue
            if kind=='coal' and not self.approach and self.bad.get((pos,i),0)<=t:
                self.approach=(pos,i,t+160)
            if not (self.approach and self.approach[:2]==(pos,i) and kind=='coal'):
                self.bad[pos,i]=max(self.bad.get((pos,i),0),t+4)
        return super().choose(s,p,t)

    def diagnostics(self,p):
        return dict(super().diagnostics(p),openings=self.openings,mouth_target=self.approach)

def verify_mouth():
    check()
    check_rules()
    g=np.full(GRID_CELLS,5,np.int8)
    s=dict(y=70,x=.5,z=.5,air=300,hand='wooden_pickaxe',pitch=50,yaw=0,coal=0,torch=0,stick=1)
    p=dict(grid=g,ray=dict(hit='block',type='coal_ore',distance=1.4))
    for h in range(3):g[grid_index(0,h,1)]=1
    a=Mouth()
    a.choose(s,p,0)
    assert a.heading!=0 and a.openings[0]=='empty'
    g[grid_index(0,0,2)]=6
    a=Mouth()
    assert a.choose(s,p,0)[0]=='walk' and a.heading==0
    g[grid_index(0,0,1)]=6
    assert a.choose(dict(s,z=1.5),p,16)[0]=='chop'
    for code in (7,8):
        g[grid_index(0,0,1)]=1
        g[grid_index(1,0,1)]=code
        a=Mouth()
        a.choose(s,p,0)
        assert a.heading!=0 and not a.approach
    print('MOUTH_OK')

if __name__=='__main__':
    verify_mouth()
    if '--worker' in sys.argv:
        seed=int(sys.argv[-1])
        assert seed in SEEDS
        BLOCK_CODES.update(hardened_clay=10,stained_hardened_clay=10,
                           tallgrass=11,double_plant=11,red_flower=11,yellow_flower=11)
        CODE_NAMES.update({10:'terracotta',11:'plant'})
        with (PREVIOUS/str(seed)/'trace.jsonl').open() as f:r=json.loads(next(f))
        start=dict(zip('xyz',r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
        pilot(seed,Mouth,PREVIOUS.parent/'route11',2600,start)
