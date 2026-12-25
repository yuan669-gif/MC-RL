"""Reproduce only random indices and first-batch loss; no optimization."""
from probe_near03 import *
from active_hunt import WEIGHT,digest
from yolo03_data import Yolo03Sampler
from yolo02_model import TinyYolo02Aux,losses
from collections import Counter
import torch

def run():
    guard()
    torch.set_num_threads(2)
    sampler=Yolo03Sampler()
    cfg=json.loads((RUN/'FROZEN_SELECTION.json').read_text())
    for f,h in cfg['code'].items():
        if Path(f).name in ('train_yolo03.py','yolo03_data.py'):
            assert digest(Path(f))==h
    counts=Counter()
    seen=set()
    first=None
    pick=sampler._pick
    def log_pick(group,rng):
        g=np.random.default_rng(0)
        g.bit_generator.state=rng.bit_generator.state
        pool=sampler.new[group]
        a=pool[int(g.integers(len(pool)))]
        counts[a['split']]+=1
        seen.add((a['split'],a['frame_id']))
        return pick(group,rng)
    sampler._pick=log_pick
    for ep in range(1,13):
        for step in range(1,121):
            rng=np.random.default_rng([20261218,ep,step])
            if ep==1 and step==1:
                im,lab=sampler.batch(1,1)
                net=TinyYolo02Aux()
                net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=False)['state_dict'])
                with torch.no_grad():first=losses(net(torch.from_numpy(im)),lab,True).tolist()
                continue
            # Per-step independent RNG; old replay is drawn only after these 12.
            for k in ['water_empty']*4+['other_empty']*2+['water_prey']*4+['wolf_other']*2:
                log_pick(k,rng)
        if ep in [2,12]:
            out=dict(epoch=ep,counts=dict(counts),distinct=dict(Counter(k for k,i in seen)),first=first,
                 original=json.loads((RUN/'preflight_train.json').read_text())['loss_components'])
            print(out)
            (OUT.parent/'hunt04'/f'audit_ep{ep}.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':run()
