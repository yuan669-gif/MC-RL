"""Diagnostic only: pair frozen detections with initial spawn distance, never later frames."""
import csv,math,json
import numpy as np
from active_hunt import Vision,BASE,HERE,guard
from resolution_pairs import difference

def inputs():
    for seed in (9510,9511,9512,9513,9516,9515,9517):
        p=BASE/'hunt_crop_01'/str(seed)
        poses=[json.loads(s) for s in (p/'trace.jsonl').read_text().splitlines()]
        ds={(r['pose'],r['kind']):r['distance'] for r in poses}
        with np.load(p/'pairs.npz') as z:
            for im,m,k,i,t in zip(z['pov'],z['mask'],z['species'],z['pose'],z['ticks']):
                if t==0 and k!='wolf':
                    yield seed,k,ds[i,k],im,m
    for seed in (8910,8911):
        with np.load(HERE/'resolution_01'/f'{seed}_128.npz') as z:
            for im,m0,m1,k,pose in zip(z['images'],z['before'],z['after'],z['species'],z['pose']):
                yield seed,k,float(pose[3]),im,difference(m0,im,m1)

def collect():
    guard()
    vision=Vision()
    rows=[]
    for seed,k,d,im,m in inputs():
        options=[]
        for det in vision(im):
            x,y,u,v=map(round,det['box'])
            overlap=m[y:v,x:u].sum()
            iou=overlap/max(1,m.sum()+(v-y)*(u-x)-overlap)
            if iou>.25 and det['mass']>=.32 and det['obj']>=.22 and det['wolf']<.5:
                options.append((det['score'],det))
        row=dict(seed=seed,actual=k,dist=d,kind='',w='',h='',cx='',cy='',score='')
        if options:
            det=max(options,key=lambda p:p[0])[1]
            row.update({n:det[n] for n in ('kind','w','h','cx','cy','score')})
        rows.append(row)
    with (BASE/'range_samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in ('cow','pig','sheep','chicken'):
        rs=[r for r in rows if r['actual']==k and r['kind'] and r['seed'] not in (9515,9517,8911)]
        for near in [True,False]:
            vals=[r['dist']*math.sqrt(r['w']*r['h'])/(1+((r['cx']-64)**2+(r['cy']-64)**2)/1024)**.75 for r in rs if (r['dist']<=2)==near]
            if vals:print(k,near,len(vals),np.round(np.percentile(vals,[10,50,80,90]),2))

if __name__=='__main__':
    collect()
