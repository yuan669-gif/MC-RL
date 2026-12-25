"""Offline terrain hypotheses. Nothing here is imported by the agent."""
import gzip
import json
import math
import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = [11, 23, 47, 83, 149, 211, 307, 401, 503, 607]

def openings(seed):
    points=[]
    for root in (ROOT/'experiments/hunt_20261214/native_128', ROOT/'route3'):
        for path in sorted(root.glob('*/%d/trace.jsonl'%seed)):
            if not path.parts[-3].startswith(('joint','course_hunt_0','day_','five_logs')):
                continue
            with path.open(encoding='utf8') as f:
                row=json.loads(next(f))
            if row['tick']==0:
                points.append(row['xyz'] if 'xyz' in row else [row['state'][k] for k in 'xyz'])
    return np.array(points)

def candidates(seed,base):
    with gzip.open(HERE/f'terrain-{seed}.gz') as f:
        x0,z0,r=struct.unpack('>iii',f.read(12))
        blocks=np.frombuffer(f.read(),np.uint8).reshape(2*r+1,2*r+1,128)
    # Avoid logs, leaf canopies, water, lava, gravel, sand and empty cavities.
    solid=np.isin(blocks,[1,2,3,13,14,15,16,21,24,48,56,73,82,110,129,172])
    ground=(np.arange(128)*solid).max(axis=2)+1
    best={}
    for i,j,y in np.argwhere(blocks==16).tolist():
        x,z=x0+i-r,z0+j-r
        d=math.hypot(x+.5-base[0],z+.5-base[2])
        if d>18 or not 2<=min(i,j)<=max(i,j)<2*r-1:continue
        top=int(ground[i,j])
        depth=top-y
        if not 1<=depth<=23:continue
        if not np.all(solid[i,j,y-2:top]) or 13 in blocks[i,j,y-2:top]:continue
        if not np.isin(blocks[i,j,top:top+3],[0,31,32,37,38,78,175]).all():continue
        near=blocks[i-1:i+2,j-1:j+2,y-2:top+2]
        if np.isin(near,[8,9,10,11]).any():continue
        nearby=int((blocks[i-1:i+2,j-1:j+2,y-1:y+2]==16).any(2).sum())
        same=int((blocks[i,j,y-2:top]==16).sum())
        walls=int((near[:,:,:min(depth,4)]==0).sum())
        steep=int(np.ptp(ground[i-1:i+2,j-1:j+2]))
        score=.9*d+1.15*depth+.65*abs(top-base[1])+.6*steep+walls-1.05*nearby-1.5*min(same,2)
        item=dict(x=x+.5,z=z+.5,y=y,ground=top,depth=depth,nearby=nearby,same=same,
                  dx=x+.5-base[0],dz=z+.5-base[2],distance=round(d,2),cost=round(score,2))
        if (x,z) not in best or best[x,z]['y']<y:best[x,z]=item
    options=sorted(best.values(),key=lambda x:x['cost'])
    result=[]
    for opt in options:
        if all(math.hypot(opt['x']-p['x'],opt['z']-p['z'])>=3 for p in result):
            result.append(opt)
        if len(result)==3:break
    return result

def main():
    data={}
    for seed in SEEDS:
        pts=openings(seed)
        base=np.median(pts,axis=0)
        span=np.linalg.norm(pts[:,None,[0,2]]-pts[None,:,[0,2]],axis=-1).max()
        opts=candidates(seed,base) if seed!=23 else []
        data[seed]=dict(center=base.tolist(),n=len(pts),span=round(float(span),2),
                        low=pts.min(0).tolist(),high=pts.max(0).tolist(),options=opts)
        print(seed,base,len(pts),round(span,2),opts[:1])
    (HERE/'survey.json').write_text(json.dumps(data,indent=2)+'\n')
    # Only horizontal anchors and waypoints go into the optional diagnostic.
    routes=[dict(home=[s['center'][0],s['center'][2]],
                 targets=[[p['x'],p['z'],p['y']] for p in s['options']])
            for s in data.values() if s['options']]
    (HERE/'waypoints.json').write_text(json.dumps(routes,indent=2)+'\n')

if __name__=='__main__':main()
