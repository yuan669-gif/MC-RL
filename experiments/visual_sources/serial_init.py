from pathlib import Path
import hashlib
import torch
import numpy as np

P=Path(__file__).resolve().parent
for name,src,digest in [
    ('wood03','wood_yolo_01/best.pt','cd6f4cdd6ad4718c4271cae95d4cba19389a7c82973ff612e93d1b80d934232f'),
    ('hunt06','hunt_20261214/native_128/hunt05/best.pt','59394ee261a663af679c0cc7566eb0f92c562bbc383ca1397945ea8c255d7a8d')]:
    path=P.parent/src
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    ck=torch.load(path,map_location='cpu',weights_only=False)
    params={k:v.detach().numpy() for k,v in ck['state_dict'].items()}
    np.savez(P/'pi2_batch01'/(name+'_init.npz'),**params)
    print(name,len(params))
