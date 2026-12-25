"""Independent teacher pilot. Only the worker extends its training grid vocabulary."""
from mine_stairs import (Stairs,DIR,HERE,SEEDS,guard,pilot,check,np,sys,subprocess)
from mc_rl.privileged import BLOCK_CODES,CODE_NAMES,GRID_MIN,GRID_SHAPE,grid_index
import json
OUT=HERE/'native_128/mine_stairs02'

class Seams(Stairs):
    solid=Stairs.solid+(10,)
    materials=Stairs.materials+('terracotta',)
    target=None
    def descend(self,depth,g):
        # Only follow a seam that can be reached on the current horizontal plane.
        grid=g.reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])
        points=np.argwhere(grid[-GRID_MIN[1]:2-GRID_MIN[1]]==6)
        candidates=[]
        for y,z,x in points:
            dx,dz=int(x)+GRID_MIN[0],int(z)+GRID_MIN[2]
            dist=abs(dx)+abs(dz)
            if 0<dist<=8:candidates.append((dist,dx,dz))
        self.target=min(candidates,default=None)
        return self.target is None and depth<10
    def bonus(self,i,depth,down,g):
        if self.target is None:return 0
        _,dx,dz=self.target[:3]
        u,v=DIR[i]
        return 25 if u*dx+v*dz>0 else 0
    def diagnostics(self,p):
        g=p['grid']
        return dict(seam=self.target,coal_cells=int(np.sum(g==6)),
                    support=[int(g[grid_index(x,-1,z)]) for x,z in DIR],
                    wall=[int(g[grid_index(x,0,z)]) for x,z in DIR])

def test():
    from mc_rl.privileged import GRID_CELLS
    g=np.ones(GRID_CELLS,np.int8)
    g[grid_index(3,0,2)]=6
    a=Seams()
    assert not a.descend(4,g) and a.target==(5,3,2)
    assert a.bonus(0,4,False,g)>a.bonus(2,4,False,g)
    g[grid_index(3,0,2)]=5
    assert a.descend(4,g) and not a.descend(10,g)
    check()

def main(teacher=Seams,out=OUT):
    if '--worker' in sys.argv:
        BLOCK_CODES.update(hardened_clay=10,stained_hardened_clay=10)
        CODE_NAMES[10]='terracotta'
        pilot(int(sys.argv[-1]),teacher,out,2600)
    elif '--check' in sys.argv:test()
    else:
        test()
        out.mkdir(exist_ok=True)
        for seed in reversed(SEEDS):
            guard()
            dest=out/str(seed)
            if (dest/'result.json').exists():continue
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',sys.argv[0],'--worker',str(seed)],check=True)
            guard()
            rows=[json.loads(x) for x in (dest/'trace.jsonl').read_text().splitlines()]
            print('DIAGNOSTICS',seed,'max depth',max(r['depth'] for r in rows),
                  'tunnel ticks',4*sum(r['mode']=='tunnel' for r in rows),
                  'coal in grid',4*sum(bool(r['coal_cells']) for r in rows),
                  'ore under crosshair',sum((r['ray'] or {}).get('type')=='coal_ore' for r in rows),flush=True)
            print('CLOSED',seed,flush=True)

if __name__=='__main__':main()
