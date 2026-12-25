"""Offline checks and observation-only diagnostics for the frozen hunting models."""
from collections import deque
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOOD = ROOT / 'project/mc_hw/experiments/food_tools'
RUN = FOOD / 'runs/hunting_close_factor_03'
sys.path[:0] = [str(HERE/'code'), str(ROOT/'upstream'), str(FOOD), str(ROOT)]
from run_wood_navigation import guard


def load_models():
    import torch
    import mc_rl
    mc_rl.__path__.append(str(FOOD/'mc_rl'))
    from mc_rl.hunt_local_species import load_species
    from mc_rl.hunt_close_factor import FactorNet
    torch.set_num_threads(1)
    visual, meta = load_species(RUN/'weights/visual.pt')
    data = torch.load(RUN/'training/candidate.pt', map_location='cpu')
    net = FactorNet().eval()
    net.load_state_dict(data['state_dict'])
    return visual, float(meta['threshold']), net, data['validation']


def check_food():
    from final_bc_wood.features import MEAT_ITEMS, snapshot, EpisodeMemory, vectorize
    from final_bc_wood.tasks import TaskTracker, get_task, TASK_INDEX
    from final_bc_wood.macros import expand, action_mask, MACRO_INDEX
    from survive_day.constants import INVENTORY_ITEMS, EQUIP_ITEMS
    import importlib.util
    spec = importlib.util.spec_from_file_location('legacy', ROOT/'experiments/wood_feedback_20261210/code/final_bc_wood/features.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    assert len(set(MEAT_ITEMS)) == 10
    for item in MEAT_ITEMS:
        assert item in INVENTORY_ITEMS and item in EQUIP_ITEMS
        mem = EpisodeMemory()
        obs = dict(inventory={}, life_stats=dict(food=15), equipped_items={'mainhand': {'type': 'air'}})
        mem.observe(snapshot(obs))
        tracker = TaskTracker(get_task('eat'))
        tracker.start(snapshot(obs, mem), mem)
        for i, macro in enumerate(('forward','equip_meat','eat'), 1):
            if i == 1:
                obs['inventory'][item] = 1
            if i == 2:
                obs['equipped_items']['mainhand']['type'] = item
            if i == 3:
                obs['inventory'][item] = 0
                obs['life_stats']['food'] = 17
            mem.ticks = i
            s = snapshot(obs, mem)
            old = legacy.snapshot(obs, mem)
            for task in ('wood', 'hunt', 'survive_day'):
                assert np.array_equal(vectorize(s, TASK_INDEX[task]),legacy.vectorize(old, TASK_INDEX[task]))
            tracker.update(s, macro, 1)
            assert s['meat'] == int(i < 3)
            if i == 1:
                assert action_mask(s)[MACRO_INDEX['equip_meat']]
                assert expand('equip_meat', s, 8)[0]['equip'] == item
            if i == 2:
                assert action_mask(s)[MACRO_INDEX['eat']] and expand('eat', s, 8)[0]['use']
        assert tracker.success and tracker.done['ate'] == 3
    print('FOOD_OK',len(MEAT_ITEMS),'items; fixed network inputs')


def metrics(y, pred):
    tp = int((y & pred).sum())
    return dict(positive=int(y.sum()), tp=tp, fp=int((pred & ~y).sum()),
                precision=round(tp/max(1,int(pred.sum())),5), recall=round(tp/max(1,int(y.sum())),5))


def offline():
    import torch
    check_food()
    visual, threshold, net, cfg = load_models()
    print('MODEL',threshold,cfg['alignment_threshold'],cfg['attack_threshold'],flush=True)
    summary, total = {}, []
    for path in sorted((RUN/'validation').glob('world_*.npz')):
        with np.load(path) as d, torch.inference_mode():
            frames, scalars = d['pov'],d['scalars']
            # Verify the original scalar convention by regenerating visual peaks.
            heat = visual.scores(torch.from_numpy(frames[::20])).numpy()
            ys,xs = np.unravel_index(heat.reshape(len(heat),-1).argmax(1), (32,32))
            peak = np.stack(((xs+.5)/32,(ys+.5)/32,heat.max((1,2))),axis=1)
            assert np.allclose(peak,scalars[::20,1:],atol=1e-4)
            ids = np.arange(len(frames)-3)[:,None] + np.arange(4)
            def predict(values):
                out = []
                for batch in np.array_split(ids, (len(ids)+31)//32):
                    logits = net(torch.from_numpy(frames[batch]),torch.from_numpy(values[batch]))
                    out.append(np.stack([logits[k].softmax(-1)[:,j].numpy()
                                         for k,j in [('alignment',1),('attack',1),('range',2)]],1))
                a,b,f = np.concatenate(out).T
                return (a>=cfg['alignment_threshold']) & (b>=cfg['attack_threshold']) & (f<.5)
            raw = predict(scalars)
            masked = scalars.copy()
            masked[masked[:,3]<threshold,1:] = [.5,.5,0]
            detected = scalars[:,3]>=threshold
            truth = d['attackable'][3:].astype(bool)
            # Two confirmations in the last three observations, including now.
            stable = raw & (np.r_[False,raw[:-1]] | np.r_[False,False,raw[:-2]])
            votes = detected[3:] & (detected[2:-1] | detected[1:-2])
            arrays = np.stack([truth,raw,predict(masked),stable,votes,stable & votes],1)
            total.append(arrays)
            summary[path.stem] = report(arrays)
            print(path.stem,summary[path.stem]['combined'],flush=True)
    summary['total'] = report(np.concatenate(total))
    print('OFFLINE',summary['total'])
    (HERE/'validation.json').write_text(json.dumps(dict(threshold=threshold, results=summary),indent=2))


def report(arrays):
    return {k:metrics(arrays[:,0],p) for k,p in zip(
        ('original','masked','confirmed','detector_vote','combined'),arrays.T[1:])}


if __name__ == '__main__':
    guard()
    offline()
