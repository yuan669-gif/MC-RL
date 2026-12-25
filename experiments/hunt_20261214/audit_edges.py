"""Audit frozen selections, and score identical frames without replaying the game."""
import csv
import json
import cv2
import numpy as np
import torch
from train_edges import (RUN,BASE,PARENT,GroundNet,config,guard,load_native,digest,
                         ground_data,ground_scores,ground_stats,edge,TEST)
from compare_resolution import score


def read(f):
    return json.loads((RUN/f).read_text())


def main():
    guard()
    cv2.setNumThreads(1)
    cfg = config()
    prior = read('config.json')
    assert prior==json.loads((edge.OUT/'preflight.json').read_text())
    assert set(prior)-set(cfg)=={'patches','baseline'}
    assert all(prior[k]==v for k,v in cfg.items())
    history = list(map(json.loads,(RUN/'history.jsonl').read_text().splitlines()))
    sel = read('selection.json')
    for name,epochs in zip(('verifier','ground'),config()['epochs']):
        rows = [r for r in history if r['stage']==name.upper()+'_CAL']
        assert [r['epoch'] for r in rows]==list(range(1,epochs+1))
        assert all(np.isfinite(r['loss']) for r in rows)
        best = max(rows,key=lambda r:r['score'])
        assert all(best[k]==v for k,v in sel[name].items())
    parent,head,t0 = load_native(PARENT)
    net,cls,t = load_native(RUN/'candidate.pt')
    assert t==sel['verifier']['threshold'] and parent.alpha==net.alpha
    for k,v in head.state_dict().items():
        assert torch.equal(v,cls.state_dict()[k])
    state = torch.load(RUN/'ground.pt',map_location='cpu')
    ground = GroundNet()
    ground.load_state_dict(state['model'])
    assert state['selection']==sel['ground']
    torch.set_num_threads(2)
    cutoff = sel['ground']['threshold']
    for s,a in zip(edge.TEST,TEST):
        data = ground_data((s,),(a,))
        pr = ground_scores(ground,data)
        assert ground_stats(pr,data[1],cutoff)==read('validation.json')['drop'][str(s)]
        print('GROUND',s,[(k,int((pr[data[1]==k]>=cutoff).sum()),int((data[1]==k).sum()))
                         for k in np.unique(data[1])],flush=True)
    drop = read('drop_replay.json')
    rows = []
    for run in ('field_01','field_02'):
        folder = BASE/run
        with (folder/'summary.csv').open() as f:
            runs = list(csv.DictReader(f))
        for info in runs:
            seed = info['seed']
            path = folder/seed
            trace = list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
            with np.load(path/'frames.npz') as z:
                assert [r['tick'] for r in trace]==list(z['ticks'])
                frames = z['frames']
            pr = ground_scores(ground,(torch.from_numpy(frames),None))
            if run=='field_02':
                np.testing.assert_allclose(pr,[r['risk'] for r in drop[seed]],atol=1e-5)
            start,end = int(info['aim_start']),int(info['aim_start'])+int(info['aim_ticks'])
            group = []
            for im,r,g in zip(frames,trace,pr):
                tick = r['tick']
                old = score(parent,head,im,'native128',t0)
                new = score(net,cls,im,'native128',t)
                if run=='field_02':
                    # ShiftTracker deliberately masks the confidence during a
                    # forced move. NativeTracker records raw XY and kind throughout.
                    expected = 0. if r.get('suppressed') else old[2]
                    assert abs(expected-r['confidence'])<1e-4 and list(old[:2])==r['native_xy'] and old[3]==r['predicted'], (seed,tick,old,r)
                a = dict(run=run,seed=seed,tick=tick,action=r['action'],end=info['end'],
                         stall=info['end']=='budget' and start<=tick<end,
                         old=old[2],new=new[2],old_kind=old[3],new_kind=new[3],
                         old_x=old[0],old_y=old[1],x=new[0],y=new[1],
                         parent=old[2]>=t0,fixed=new[2]>=t0,selected=new[2]>=t,
                         forward=bool(r['motion'].get('forward')),risk=float(g),alert=bool(g>=cutoff))
                group.append(a)
            rows.extend(group)
            for key in ('stall','attempt'):
                sub = [r for r in group if (r['stall'] if key=='stall' else r['action']=='attempt')]
                if sub:
                    print(run,seed,key,len(sub),[sum(r[k] for r in sub) for k in ('parent','fixed','selected')],flush=True)
    assert len(rows)==3110
    with (RUN/'field_replay.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('AUDIT_OK',len(rows),{k:digest(RUN/k) for k in ('ground.pt','candidate.pt')})


if __name__=='__main__':
    main()
