"""Evaluate a final-frame veto only. Never change search, tracking or weights."""
import json
import numpy as np
from hunt_probe import HERE, RUN, guard, load_models, metrics


def check():
    import torch
    _, threshold, net, cfg = load_models()
    reference = json.loads((HERE/'validation.json').read_text())
    assert threshold == reference['threshold']
    levels = [threshold, .5, .7, .8, .9, .95]
    worlds = {}
    for path in sorted((RUN/'validation').glob('world_*.npz')):
        with np.load(path) as data, torch.inference_mode():
            frames, scalars = data['pov'], data['scalars']
            truth = data['attackable'][3:].astype(bool)
            scores = scalars[:,3]
            ids = np.arange(len(frames)-3)[:,None]+np.arange(4)
            ready = []
            for i in range(0,len(ids),32):
                batch = ids[i:i+32]
                logits = net(torch.from_numpy(frames[batch]),torch.from_numpy(scalars[batch]))
                a,b,f = [logits[k].softmax(-1)[:,j].numpy()
                         for k,j in [('alignment',1),('attack',1),('range',2)]]
                ready.append((a>=cfg['alignment_threshold']) &
                             (b>=cfg['attack_threshold']) & (f<.5))
            ready = np.concatenate(ready)
            seen = scores>=threshold
            vote = ready & (np.r_[False,ready[:-1]] | np.r_[False,False,ready[:-2]])
            vote &= seen[3:] & (seen[2:-1] | seen[1:-2])
            assert metrics(truth,vote)==reference['results'][path.stem]['combined']
            worlds[path.stem] = (truth,vote,scores[3:])
    assert set(worlds)==set(reference['results'])-{'total'}
    worlds['total'] = tuple(np.concatenate(arrays) for arrays in zip(*worlds.values()))
    runs = {}
    for name in ('pilot_08','pilot_09','field_01'):
        for path in sorted((HERE/name).glob('*/trace.jsonl')):
            rows = map(json.loads,path.read_text().splitlines())
            runs[name+'/'+path.parent.name] = [r['confidence'] for r in rows if r['action']=='attempt']
    result = {}
    for level in levels:
        validation = {k:metrics(t, v & (s>=level)) for k,(t,v,s) in worlds.items()}
        kept = {k:sum(x>=level for x in values) for k,values in runs.items()}
        result[str(level)] = dict(validation=validation, retained_attempts=kept)
        print(level,validation['total'],'flat',sum(v for k,v in kept.items() if k.startswith('pilot')),
              'field',sum(v for k,v in kept.items() if k.startswith('field')))
    (HERE/'confidence_results.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    guard()
    check()
