"""Read only the original standard-observation frames; no game starts."""
from joint_day import HERE,np,cv2
from wood_single_controller import SingleWood,opening_below
from wood_batch_controller import break_evidence
from wood_close_signal import FrozenTrunkSignal,CHECKPOINT_SOURCE
from benchmark_wood import ROOT
import json,sys
def episodes(model):
    for seed in [149,11,211,401,23]:
        path=HERE/'native_128/joint06'/str(seed)
        if not (path/'result.json').exists():continue
        a=list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
        f=np.load(path/'frames.npz')
        frames=dict(zip(f['ticks'],f['frames']))
        for i,r in enumerate(a):
            if r['macro']!='chop' or (i and a[i-1]['macro']=='chop'):continue
            seq=[]
            for row in a[i:i+16]:
                if row['macro'] not in ('chop','noop'):break
                im=cv2.resize(frames[row['tick']],(64,64),interpolation=cv2.INTER_AREA)
                seq.append((im,dict(row['state']),row))
            if len(seq)>=2:yield seed,seq
def green(im):
    r,g,b=im[29:35,29:35].astype(float).transpose(2,0,1)
    return round(float(((g>r*1.08)&(g>b*1.15)).mean()),2)
if __name__=='__main__':
    model=FrozenTrunkSignal(ROOT/CHECKPOINT_SOURCE)
    for seed,seq in episodes(model):
        start=seq[0][0]
        print(seed,seq[0][2]['tick'],'green',[green(im) for im,_,_ in seq])
        for k,(im,s,row) in enumerate(seq):
            if seed==149 or k in (0,8):
                results=break_evidence(start,im,True)
                print(k,row['macro'],results['removed'],round(results['patch_change'],1),opening_below(start,im),model.confirm(im)['confirmed'],(model.first_target(im,True) or {}).get('width'),s['log'])
