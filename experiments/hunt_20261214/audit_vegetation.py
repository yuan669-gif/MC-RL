"""Score vegetation veto on unchanged, labeled validation frames and prior field recordings."""
import csv
import json
from collections import Counter
import cv2
import torch
import numpy as np
from hunt_probe import HERE,guard
from train_native import TEST,REPLAY,load_native,digest
from native_rgb import records
from compare_resolution import score,overlaps
from edge_samples import scenes,edge
from vegetation import vegetation

BASE = HERE/'native_128'
OUT = BASE/'birch_01'
MODEL = BASE/'hard_01/candidate.pt'
CUT = .45


def main():
    guard()
    cv2.setNumThreads(1)
    net,cls,_ = load_native(MODEL)
    torch.set_num_threads(2)
    assert digest(MODEL)=='8ce75b643495e9a8e5bab9375bd3f12f8f45b00669befd08246a748e27551204'
    output = dict(model=digest(MODEL),filter=digest(HERE/'vegetation.py'),threshold=CUT)
    labeled = {}
    for seed in TEST+REPLAY+edge.TEST:
        counts = Counter()
        if seed in edge.TEST:
            ims,bands = scenes((seed,))
            source = [('empty',im,None,b) for im,b in zip(ims,bands)]
        else:
            source = records(seed)
        for name,im,mask,group in source:
            x,y,p,kind,_ = score(net,cls,im,'native128',CUT)
            counts[name+'_frames'] += 1
            if p<CUT:
                continue
            veto = vegetation(im,x,y)
            if name=='empty':
                counts['empty_fp']+=1
                if veto:
                    counts['empty_removed']+=1
            elif overlaps(mask,x,y):
                counts[name+'_hit']+=1
                counts[name+'_correct']+=int(kind==name)
                if veto:
                    counts[name+'_lost']+=1
                    print('LOST',seed,name,group,x,y,veto,flush=True)
        labeled[seed]=dict(counts)
        print('LABELED',seed,dict(counts),flush=True)
    output['labeled']=labeled
    replay = list(csv.DictReader((BASE/'hard_01/field_replay.csv').open()))
    replay_row = {(a['run'],a['seed'],int(a['tick'])):a for a in replay}
    field = {}
    for run in ('field_01','field_02','field_03'):
        for seed in ('8520','8521','8522','9130','9131','9132'):
            path = BASE/run/seed
            rows = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
            with np.load(path/'frames.npz') as z:
                ims = z['frames']
                assert list(z['ticks'])==[r['tick'] for r in rows]
            counts = Counter()
            for im,r in zip(ims,rows):
                if run=='field_03':
                    if not r['seen']:
                        continue
                    x,y=r['native_xy']
                else:
                    a = replay_row[run,seed,r['tick']]
                    if a['fixed']!='True':
                        continue
                    x,y=int(a['x']),int(a['y'])
                v = vegetation(im,x,y)
                counts['seen']+=1
                if v:
                    counts[v]+=1
                    counts['removed']+=1
                if r['action']=='attempt':
                    counts['attempts']+=1
                    counts['blocked']+=int(bool(v))
            field[run+'/'+seed]=dict(counts)
            if run=='field_03':
                print('REPLAY',seed,dict(counts),flush=True)
    output['field']=field
    OUT.mkdir(exist_ok=True)
    (OUT/'check.json').write_text(json.dumps(output,indent=2))
    print('CHECK_OK',flush=True)


if __name__=='__main__':
    main()
