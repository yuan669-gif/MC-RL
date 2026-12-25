"""Training teacher only. Track nearby coal across the next three lower levels."""
from mine_seams import Seams,main,HERE,np,GRID_SHAPE,GRID_MIN,grid_index,sys
from mc_rl.privileged import GRID_CELLS
OUT=HERE/'native_128/mine_stairs03'

class Depth(Seams):
    stop_on_break=True
    sand_walk=True
    def descend(self,depth,g):
        grid=g.reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])
        targets=[]
        for y,z,x in np.argwhere(grid[:2-GRID_MIN[1]]==6):
            dx,dy,dz=int(x)+GRID_MIN[0],int(y)+GRID_MIN[1],int(z)+GRID_MIN[2]
            d=abs(dx)+abs(dz)
            if d and depth-dy<=13:
                # Prefer reachable seams. A steep descent needs lateral room.
                cost=d+max(0,-dy)+3*max(0,-dy-d)
                targets.append((cost,dx,dz,dy))
        self.target=min(targets,default=None)
        return self.target[3]<0 if self.target else depth<10

def verify():
    g=np.ones(GRID_CELLS,np.int8)
    a=Depth()
    g[grid_index(4,-2,0)]=6
    assert a.descend(10,g) and a.target==(6,4,0,-2)
    assert a.bonus(3,10,True,g)>a.bonus(1,10,True,g)
    g[grid_index(0,1,3)]=6
    assert not a.descend(8,g)
    g.fill(1)
    g[grid_index(0,-1,1)]=9
    s=dict(y=70,x=.5,z=.5,air=300,hand='wooden_pickaxe',pitch=0,yaw=0,coal=0,torch=0,stick=1)
    assert Depth().choose(s,dict(grid=g),0)[0]=='hold'
    g[grid_index(0,-2,1)]=10
    assert Depth().choose(s,dict(grid=g),0)[0]=='walk'
    s.update(hand='air')
    assert a.choose(s,dict(grid=g),4)[0]=='equip_pickaxe'
    print('DEPTH_OK')

if __name__=='__main__':
    verify()
    main(Depth,OUT)
