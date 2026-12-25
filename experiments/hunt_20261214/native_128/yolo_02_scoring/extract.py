"""Offline only. Regenerate candidate cache from immutable final checkpoints."""
import sys, hashlib, json
from pathlib import Path
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path[:0]=[str(BASE/'yolo_02_prep'),str(BASE.parent)]
from hunt_probe import guard
from yolo02_data import local_eval_records,CAL_LOCAL,CAL_BG,TEST_LOCAL,TEST_BG
from yolo02_model import candidate_batch,TinyYolo02,TinyYolo02Aux

@torch.inference_mode()
def infer(model,images,original):
    rows=[]
    for start in range(0,len(images),32):
        x=torch.from_numpy(images[start:start+32])
        outputs=model(x)
        def frozen(_):
            return outputs
        obj=candidate_batch(frozen,x,mode='objectness')
        old=candidate_batch(frozen,x,mode='target') if original else [None]*len(obj)
        for a,b in zip(obj,old):
            rows.append(dict(d=a[:,:12].tolist(),old=[] if b is None else b[:,:6].tolist()))
    return rows

def extract():
    guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    frozen=json.loads((BASE/'yolo_02/FROZEN_SELECTION.json').read_text())['configs']
    for arm,cls in [('A',TinyYolo02),('B',TinyYolo02Aux)]:
        path=BASE/'yolo_02'/arm/(arm+'_final.pt')
        cfg=frozen[arm+'_final']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sha256']
        model=cls()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict'])
        model.eval().to(memory_format=torch.channels_last)
        for split,animals,bgs in [('cal',CAL_LOCAL,CAL_BG),('test',TEST_LOCAL,TEST_BG)]:
            data=local_eval_records(animals,bgs)
            rows=infer(model,np.stack([f.pop('image') for f in data]),True)
            for r,f in zip(rows,data):
                r.update(f)
            (OUT/(arm+'_'+split+'.json')).write_text(json.dumps(rows,default=int))
            print(arm,split,len(rows))
    with (OUT/'course.jsonl').open('w') as out:
        for run in ['04','05']:
            for folder in sorted((BASE/('course_hunt_'+run)).iterdir()):
                if not folder.name.isdigit():continue
                with np.load(folder/'frames.npz') as z:
                    ticks=z['ticks'].tolist()
                    images=z['frames']
                assert ticks==[json.loads(t)['tick'] for t in (folder/'trace.jsonl').read_text().splitlines()]
                for t,row in zip(ticks,infer(model,images,False)):
                    print(json.dumps(dict(run=run,seed=int(folder.name),tick=t,d=row['d'])),file=out)
                print(run,folder.name,len(ticks))
    print('COMPLETE')
if __name__=='__main__':
    extract()
