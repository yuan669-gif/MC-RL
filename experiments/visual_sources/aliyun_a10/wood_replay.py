"""Original wood proposal NMS, shoreline/lava gate and first target center."""
import sys, json, hashlib
import numpy as np
from pathlib import Path

out=Path(__file__).resolve().parent/'run01'
exp=out.parents[2]
sys.path[:0]=[str(exp/'wood_yolo_01'),str(exp/'hunt_20261214'),str(exp.parent),str(exp)]
from wood_yolo_01.evaluate import evaluate_group, FrozenTrunkSignal, CHECKPOINT_SOURCE, ROOT, torch, TrunkYOLO
from run_wood_navigation import guard
guard()
torch.set_num_threads(3)
p=out.parents[1]/'trunk_expanded'
rows=json.loads((p/'manifest.json').read_text())
seeds=[{m['seed'] for m in rows if m['split']==s} for s in ('train','val','test')]
assert len(set.union(*seeds))==sum(map(len,seeds))
images=np.load(p/'frames.npy')
test=[]
for x,m in zip(images,rows):
    if m['split']!='test':continue
    assert hashlib.sha256(x.tobytes()).hexdigest()==m['sha256']
    test.append((x,np.array(m['boxes'],np.float32).reshape(-1,4),m))
assert len(test)==180
cue=FrozenTrunkSignal(ROOT/CHECKPOINT_SOURCE)
net=TrunkYOLO().eval().requires_grad_(False)
report={}
for name,model,cut in [('01',exp/'wood_yolo_01/best.pt',.40),
                       ('03',out/'results/wood03/best.pt',.35),
                       ('03_fixed',out/'results/wood03/best.pt',.40)]:
    net.load_state_dict(torch.load(model,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    stats,records=evaluate_group(test,net,cut,cue)
    report[name]=dict(stats=stats,records=records,cut=cut)
    print(name,{k:v for k,v in stats.items() if k not in ('maps','native128','old')},flush=True)
(out/'wood_replay.json').write_text(json.dumps(report,indent=2))
