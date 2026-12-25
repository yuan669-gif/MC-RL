import json
from pathlib import Path
import torch
root=Path('/mnt/d/2027-1/AI/Assignment2')
base=torch.load('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt',map_location='cpu')
result=root/'experiments/wood_feedback_20261210/training_corrected'
saved=torch.load(result/'best.pt',map_location='cpu')
checks={key:all(torch.equal(v,saved[key][k]) for k,v in base[key].items())
        for key in ('wood_state_dict','survival_state_dict')}
assert all(checks.values()), checks
report=dict(training_complete=json.loads((result/'complete.json').read_text()),
            weights_equal_to_baseline=checks,note='Different archive hashes can result from torch serialization; tensors match exactly.')
(result/'verification.json').write_text(json.dumps(report,indent=2))
print('WEIGHTS_VERIFIED',json.dumps(checks),flush=True)
