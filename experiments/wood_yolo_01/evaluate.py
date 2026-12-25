"""One frozen operating point. The course maps never enter the score."""
import sys, json, hashlib
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wood_yolo_01.train import P,CHECK,evaluate,metrics,TrunkYOLO,torch
ROOT=P.parents[1]
sys.path.insert(0,str(ROOT))
from joint_forest import opportunity,shore_features,lava_pixels
from wood_close_signal import FrozenTrunkSignal,CHECKPOINT_SOURCE

def evaluate_group(data,net,cut,cue):
    table=evaluate(net,data)
    stats=metrics(table,cut)
    stats['native128']=metrics([r for r in table if r[2]['width']==128],cut)
    records=[]
    for (f,boxes,m),(detections,_,_) in zip(data,table):
        low=cv2.resize(f,(64,64),interpolation=cv2.INTER_AREA)
        old=opportunity(low,cue)
        legacy=cue.first_target(low,close_range=True)
        det=detections[detections[:,4]>=cut]
        safe=shore_features(low)[0]<=.18 and lava_pixels(low)<10
        def hit(x,y):
            return any(a<=x<b and c<=y<d for a,c,b,d in boxes)
        target=bool(old=='trunk' and legacy and hit(legacy['x']*2+1,legacy['y']*2+1))
        new=bool(len(det) and safe)
        found=new and hit(*((det[0,:2]+det[0,2:4])/2).tolist())
        records.append(dict(id=m['id'],seed=m['seed'],positive=bool(len(boxes)),old=old,
                            new=new,old_center=target,new_center=found,boxes=det.tolist()))
    for k in ('old','new'):
        stats[k]=dict(bg=sum(bool(r[k]) and not r['positive'] for r in records),
                      positive_triggers=sum(bool(r[k]) and r['positive'] for r in records),
                      center=sum(r[k+'_center'] for r in records),
                      false_frames=[r['id'] for r in records if r[k] and not r['positive']])
    stats['pass']=bool(stats['precision']>=.75 and stats['recall']>=.50 and
                       stats['new']['bg']<stats['old']['bg'] and stats['new']['center']>=stats['old']['center'])
    stats['maps']={str(seed):metrics([r for r in table if r[2]['seed']==seed],cut) for seed in sorted({x[2]['seed'] for x in table})}
    return stats,records

def main():
    model=TrunkYOLO()
    ck=torch.load(CHECK,map_location='cpu',weights_only=True)
    assert ck['manifest_sha256']==hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest()
    model.load_state_dict(ck['state_dict'],strict=True)
    model.eval().requires_grad_(False)
    cut=ck['val']['cut']
    assert ck['epoch']==22 and cut==.40
    rows=json.loads((P/'manifest.json').read_text())
    images=np.load(P/'frames.npy')
    assert len(rows)==len(images)
    seeds={k:{x['seed'] for x in rows if x['split']==k} for k in ('train','val','test')}
    assert sum(map(len,seeds.values()))==len(set.union(*seeds.values()))
    cue=FrozenTrunkSignal(ROOT/CHECKPOINT_SOURCE)
    out=dict(epoch=ck['epoch'],cut=cut,sha256=hashlib.sha256(CHECK.read_bytes()).hexdigest())
    for split in ('val','test'):
        data=[]
        for f,m in zip(images,rows):
            if m['split']==split:
                assert hashlib.sha256(f.tobytes()).hexdigest()==m['sha256']
                data.append((f,np.array(m['boxes'],np.float32).reshape(-1,4),m))
        stats,records=evaluate_group(data,model,cut,cue)
        if split=='val':assert all(stats[k]==v for k,v in ck['val'].items())
        print(split,json.dumps({k:v for k,v in stats.items() if k!='maps'}))
        out[split]=stats
        (P/(split+'_predictions.json')).write_text(json.dumps(records,indent=1))
    (P/'frozen_scores.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
