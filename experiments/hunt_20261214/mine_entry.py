"""Fourth mining teacher probe, isolated from student observations."""
import json,sys
from mine_depth import Depth,verify,grid_index,np,GRID_CELLS,OUT as PREVIOUS
from mine_seams import BLOCK_CODES,CODE_NAMES,pilot,SEEDS
from mine_stairs import DIR

class Entry(Depth):
    # Adjacent sand is diggable, but is never a new staircase foundation.
    clearable=(9,)
    materials=Depth.materials+('sand','plant')
    def choose(self,s,p,t):
        # Keep the teacher ray specific, retain the walkable grid convention.
        g=p['grid']
        if np.any(g==11):
            g=g.copy()
            g[g==11]=1
        return super().choose(s,dict(p,grid=g),t)

    def diagnostics(self,p):
        return dict(super().diagnostics(p),columns=[
            [int(p['grid'][grid_index(x,y,z)]) for y in range(-2,3)] for x,z in DIR])

def check():
    verify()
    g=np.ones(GRID_CELLS,np.int8)
    g[grid_index(0,-2,1)]=5
    g[grid_index(0,-1,1)]=4
    s=dict(y=70,x=.5,z=.5,air=300,hand='wooden_pickaxe',pitch=65,yaw=0,coal=0,torch=0,stick=1)
    p=dict(grid=g,ray=dict(hit='block',type='plant',distance=.9))
    g[grid_index(0,0,1)]=11
    assert Entry().choose(s,p,0)[0]=='chop'
    g[grid_index(0,0,1)]=9
    p['ray']['type']='sand'
    s['pitch']=50
    assert Entry().choose(s,p,0)[0]=='chop'
    for code in (7,8,9):
        g[grid_index(0,2,1)]=code
        assert Entry().choose(s,p,0)[0]=='hold'
    print('ENTRY_OK')

if __name__=='__main__':
    check()
    if '--worker' in sys.argv:
        seed=int(sys.argv[-1])
        assert seed in SEEDS
        BLOCK_CODES.update(hardened_clay=10,stained_hardened_clay=10,
                           tallgrass=11,double_plant=11,red_flower=11,yellow_flower=11)
        CODE_NAMES.update({10:'terracotta',11:'plant'})
        with (PREVIOUS/str(seed)/'trace.jsonl').open() as f:r=json.loads(next(f))
        start=dict(zip('xyz',r['xyz']),yaw=r['yaw'],pitch=r['pitch'])
        pilot(seed,Entry,PREVIOUS.parent/'route10',2600,start)
