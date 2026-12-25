"""Teacher-only staircase followed by a two-high drift. No course maps."""
from mine_teacher import HERE,SEEDS,REPEAT,pilot,grid_index,GRID_CELLS,np,math,wrap,sys,subprocess
from run_wood_navigation import guard

OUT=HERE/'native_128/mine_stairs01'
DIR=((0,1),(-1,0),(0,-1),(1,0))
SOLID=(2,4,5,6)
class Stairs:
    solid=SOLID
    materials=('dirt','grass','stone','coal_ore','log','leaves')
    def bonus(self,i,depth,down,g):
        return 0
    def descend(self,depth,g):
        return depth<10
    def __init__(self):
        self.base=None
        self.heading=0
        self.goal=None
        self.mode='start'
        self.bad={}
        self.last=None
        self.since=0
        self.settle=0
        self.pickup=None

    def choose(self,s,p,t):
        if self.base is None:self.base=math.floor(s['y'])
        pos=tuple(math.floor(s[k]) for k in 'xyz')
        depth=self.base-pos[1]
        g=p['grid']
        assert g.size==GRID_CELLS and g.any()
        def cell(x,y,z):
            return int(g[grid_index(x,y,z)])
        def aim(yaw,pitch):
            for axis,d in ((1,wrap(yaw-s['yaw'])),(0,pitch-s['pitch'])):
                if abs(d)>2.6:
                    step=min((5,10,15,20,25,30),key=lambda v:abs(v-abs(d)))
                    step=int(math.copysign(step,d))
                    cam=np.zeros(2,np.float32)
                    cam[axis]=step/REPEAT
                    return ('yaw' if axis else 'pitch')+str(step),dict(camera=cam)
        self.goal=None
        if s['air']<300:return 'surface',dict(forward=1,jump=1)
        if s['torch']:return aim(s['yaw'],60) or ('place_torch',dict(place='torch'))
        if s['coal'] and s['stick']:return 'craft_torch',dict(craft='torch')
        if s['hand']!='wooden_pickaxe':return 'equip_pickaxe',dict(equip='wooden_pickaxe')
        if t<self.settle or abs(s['y']-round(s['y']))>.02:
            return 'settle',{}
        # Lock a cardinal course. Replan only on a hazard, stall or visible seam.
        def safe(i,down):
            x,z=DIR[i]
            floor=-2 if down else -1
            sand=getattr(self,'sand_walk',False) and not down and cell(x,-1,z)==9 and cell(x,-2,z) in self.solid+(9,)
            if cell(x,floor,z) not in self.solid and not sand:return False
            if cell(x,2,z) in (7,8,9):return False
            for y in range(floor+1,2):
                if cell(x,y,z) not in self.solid+(1,3)+getattr(self,'clearable',()):return False
                if any(cell(x+a,y,z+b) in (7,8) for a,b in DIR):return False
            return True
        sign=(pos,tuple(cell(a,h,b) for a,b in DIR for h in (1,0,-1)))
        if sign!=self.last:self.last,self.since=sign,t
        elif t-self.since>=104:
            self.bad[pos,self.heading]=t+180
            self.since=t
        choices=[]
        descend=self.descend(depth,g)
        for i in (self.heading,(self.heading+1)%4,(self.heading-1)%4,(self.heading+2)%4):
            if self.bad.get((pos,i),0)>t:continue
            x,z=DIR[i]
            down=descend and safe(i,True)
            if not down and not safe(i,False):continue
            ore=any(cell(x,h,z)==6 for h in ((1,0,-1) if down else (1,0)))
            # After reaching depth, look ahead for seams in the local teacher grid.
            seam=depth>=10 and any(cell(x*j,h,z*j)==6 for j in range(2,9) for h in (0,1))
            score=100*ore+15*seam+5*down+3*(i==self.heading)-6*((i-self.heading)%4==2)
            score+=self.bonus(i,depth,down,g)
            if self.pickup and self.pickup[0]==pos and self.pickup[1]==i and t<self.pickup[2]:score+=120
            choices.append((score,i,down))
        if not choices:
            self.mode='unsafe'
            return 'hold',dict(sneak=1)
        _,i,down=max(choices,key=lambda r:r[0])
        self.heading=i
        x,z=DIR[i]
        self.mode='stairs' if down else 'tunnel' if depth>=10 else 'detour'
        dx=pos[0]+x+.5-s['x']
        dz=pos[2]+z+.5-s['z']
        yaw=math.degrees(math.atan2(-dx,dz))
        for h in ((1,0,-1) if down else (1,0)):
            code=cell(x,h,z)
            if code==1:continue
            self.goal=(pos[0]+x,pos[1]+h,pos[2]+z)
            pitch=math.degrees(math.atan2(s['y']+1.62-self.goal[1]-.5,math.hypot(dx,dz)))
            move=aim(yaw,pitch)
            if move:return move
            ray=p.get('ray') or {}
            if (ray.get('hit')=='block' and ray.get('distance',99)<3.5
                    and ray.get('type') in self.materials):
                if code==6:self.pickup=(pos,i,t+96)
                return 'chop',dict(attack=1)
            self.bad[pos,i]=t+100
            return 'recheck',{}
        # No forward motion until all three cells are open and a floor is confirmed.
        turn=aim(yaw,s['pitch'])
        if turn:return turn
        self.settle=t+12
        return 'walk',dict(forward=1)

def check():
    g=np.ones(GRID_CELLS,np.int8)
    for x in range(-10,11):
        for z in range(-10,11):
            for h in (-1,-2):g[grid_index(x,h,z)]=5
    s=dict(x=.5,y=70,z=.5,yaw=0,pitch=65,air=300,hand='wooden_pickaxe',torch=0,coal=0,stick=1)
    p=dict(grid=g,ray=dict(hit='block',type='stone',distance=2.))
    a=Stairs()
    assert a.choose(s,p,0)[0]=='chop' and a.goal==(0,69,1)
    g[grid_index(0,-1,1)]=1
    assert a.choose(s,p,4)[0]=='walk'
    g[grid_index(0,-2,1)]=8
    assert Stairs().choose(s,p,8)[0]!='walk'
    s['y']=60
    g[grid_index(0,-1,1)]=5
    assert a.choose(s,p,20)[0]=='walk' and a.mode=='tunnel'
    s['coal']=1
    assert a.choose(s,p,24)[0]=='craft_torch'
    print('STAIRS_CHECK_OK')

if __name__=='__main__':
    if '--worker' in sys.argv:pilot(int(sys.argv[-1]),Stairs,OUT,1600)
    elif '--check' in sys.argv:check()
    else:
        check()
        OUT.mkdir(exist_ok=True)
        for seed in SEEDS:
            guard()
            if (OUT/str(seed)/'result.json').exists():continue
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
