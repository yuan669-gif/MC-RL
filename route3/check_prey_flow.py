"""Offline feasibility check, never supplies future boxes to the tracker."""
from pathlib import Path
import json
import cv2
import numpy as np
from time import perf_counter

cv2.setNumThreads(1)
base=Path(__file__).parent

def follow(frames,box):
    x,y,u,v=box
    center=np.array([(x+u)/2,(y+v)/2])
    xs=np.linspace(x+.2*(u-x),u-.2*(u-x),6)
    ys=np.linspace(y+.2*(v-y),v-.2*(v-y),6)
    pts=np.stack(np.meshgrid(xs,ys),-1).reshape(-1,1,2).astype('f')
    for prev,cur in zip(frames,frames[1:]):
        q,a,err=cv2.calcOpticalFlowPyrLK(prev,cur,pts,None,winSize=(11,11),maxLevel=2)
        rev,b,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None,winSize=(11,11),maxLevel=2)
        keep=(a&b).ravel().astype(bool)&(err.ravel()<32)&(np.linalg.norm((rev-pts)[:,0],axis=1)<1.5)
        if keep.sum()<6:return
        center+=np.median((q-pts)[keep,0],axis=0)
        pts=q[keep]
        yield center.copy()


def check(batch,seed):
    path=base/batch/str(seed)
    trace=[json.loads(l) for l in (path/'trace.jsonl').read_text().splitlines()]
    with np.load(path/'frames.npz') as z:
        assert np.array_equal(z['ticks'],np.arange(len(trace)))
        frames=[cv2.cvtColor(i,cv2.COLOR_RGB2GRAY) for i in z['frames']]
    results=[]
    for i in range(0,len(trace)-4,4):
        first,last=[trace[t]['detail'].get('target') for t in (i,i+4)]
        if not first or first['kind']!='cow':continue
        start=perf_counter()
        steps=list(follow(frames[i:i+5],first['box']))
        cost=(perf_counter()-start)*250
        if batch=='arena04' and seed==79215 and i==116:
            print('corner',first['cx'],[round(x,1) for x,y in steps])
        if not last or last['kind']!='cow':continue
        results.append([abs(first['cx']-last['cx']),abs(steps[-1][0]-last['cx']) if len(steps)==4 else np.nan,cost])
    return results


def corner():
    from prey_flow import PreyFlow
    path=base/'arena05/79215'
    trace=[json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    with np.load(path/'frames.npz') as z:frames=z['frames']
    flow=PreyFlow()
    edges=[]
    for t in range(108,137):
        row=trace[t]
        step=flow.step(t,frames[t],row['state'],row['detail'].get('target'))
        if step:
            cam,stop,extra=step
            if t==117:assert stop and cam[1]>0
            if extra['source']=='edge':
                assert stop and cam[1]>0
                edges.append(t)
            print(t,round(float(cam[1]),1),stop,extra.get('source'),extra.get('x'),extra.get('distance'))
    assert edges and len(edges)<=5

if __name__=='__main__':
    corner()
    rows=np.array([r for batch in ('arena02','arena03','arena04','arena05')
                   for seed in (79211,79215) for r in check(batch,seed)])
    valid=rows[np.isfinite(rows[:,1])]
    print('valid/total',len(valid),len(rows))
    for data in [valid,valid[valid[:,0]>=5]]:
        print('n',len(data),'mean abs dx, flow error, ms/tick',data.mean(axis=0))
