"""Score fixed previous field frames without launching Minecraft or changing weights."""
import csv
import json
import cv2
import numpy as np
import torch
from train_mobs import OUT, ROOT128, SOURCE, load_native, guard, digest
from compare_resolution import score


def main():
    guard()
    cv2.setNumThreads(1)
    ref = ROOT128/'field_01'
    with (ref/'summary.csv').open() as f:
        runs = list(csv.DictReader(f))
    paths = {'baseline': SOURCE,'local': OUT/'local_only/candidate.pt',
             'transfer': OUT/'public_then_local/candidate.pt'}
    assert digest(SOURCE) == json.loads((OUT/'config.json').read_text())['hashes']['train_01/candidate.pt']
    assert digest(paths['transfer']) == json.loads((ROOT128/'field_02/config.json').read_text())['files'][
        'experiments/hunt_20261214/native_128/transfer_01/public_then_local/candidate.pt']
    models = {k:load_native(p) for k,p in paths.items()}
    torch.set_num_threads(2)
    all_frames = []
    for run in runs:
        seed = run['seed']
        path = ref/seed
        start = int(run['aim_start'])
        end = start + int(run['aim_ticks'])
        trace = [json.loads(l) for l in (path/'trace.jsonl').read_text().splitlines()]
        with np.load(path/'frames.npz') as z:
            assert list(z['ticks']) == [r['tick'] for r in trace]
            frames = z['frames']
        current = []
        for im,r in zip(frames,trace):
            in_stall = run['end']=='budget' and start<=r['tick']<end
            row = dict(seed=seed,tick=r['tick'],action=r['action'],stall=in_stall)
            for name,(net,cls,t) in models.items():
                x,y,p,kind,_ = score(net,cls,im,'native128',t)
                if name=='baseline':
                    assert abs(p-r['confidence'])<1e-4 and (p>=t)==r['seen']
                    assert [x,y]==r['native_xy'] and kind==r['predicted']
                row.update({name+'_score':p,name+'_kind':kind,name+'_x':x,name+'_y':y,
                            name+'_seen':p>=t})
            current.append(row)
        all_frames.extend(current)
        subset = [a for a in current if a['stall'] or (run['end']=='meat' and a['action']=='attempt')]
        print(seed,len(subset),[(name,sum(a[name+'_seen'] for a in subset),
            sum(a[name+'_score']>=.55 for a in subset)) for name in models],flush=True)
    assert len(all_frames)==1442
    with (OUT/'field_replay.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=all_frames[0])
        w.writeheader()
        w.writerows(all_frames)
    print('REPLAY_OK',len(all_frames))


if __name__=='__main__':
    main()
