"""Follow edge avoidance before returning to the original heading."""
from route10 import Route,Short,Course,HERE,run,sys,fixed,torch,guard,subprocess,json,pose
from mouth_rules import detour
OUT=HERE/'native_128/route11'

class EdgeRoute(Route):
    def act(self,obs,env,t,s):
        action,name,row=super().act(obs,env,t,s)
        if self.phase=='explore' and row is not None and name=='edge_turn':
            detour(self.course,t,s['yaw'])
            row.update(edge_until=self.course.until,edge_heading=self.course.main+self.course.offset)
        return action,name,row

class EdgeProbe(EdgeRoute,Short):
    pass

def check():
    assert EdgeProbe.advance is Short.advance
    with (OUT.parent/'route10/149/trace.jsonl').open() as f:
        rows=[json.loads(line) for line in f]
    i=next(j for j,r in enumerate(rows) if r['macro']=='edge_turn')
    r,n=rows[i:i+2]
    a=Course(r['detail']['heading'])
    detour(a,r['tick'],r['state']['yaw'])
    s=dict(n['state'],dist=n['detail']['distance'])
    turn,walk=a.steer(n['tick'],s)
    assert turn>0 and not walk
    assert a.steer(a.until,dict(s,yaw=a.main+90))[0]==-90
    print('EDGE_OK',r['tick'],turn)

if __name__=='__main__':
    torch.set_num_threads(2)
    check()
    if '--worker' in sys.argv:
        run(149,EdgeProbe,OUT,fixed)
    elif '--check' not in sys.argv:
        OUT.mkdir(exist_ok=True)
        for seed in (149,76031,76033,76032):
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            script=HERE/('route11.py' if seed==149 else 'mine_mouth.py')
            print('START',seed,script.name,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',str(script),'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
        assert pose(OUT/'149')==pose(OUT.parent/'route10/149')
        for seed in (149,76031,76033,76032):
            folder=OUT/str(seed)
            result=json.loads((folder/'result.json').read_text())
            rows=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
            print('SUMMARY',seed,result['marks'],sum(r.get('macro')=='edge_turn' for r in rows),
                  sum(bool(r.get('mouth_target')) for r in rows),flush=True)
