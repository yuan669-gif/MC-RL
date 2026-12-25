"""Isolated 1200-tick diagnostic on EVAL_SEEDS, not a scored survival run."""
import argparse
import json
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch

import field_hard as hard
from field_transfer import field,BASE,HERE,ROOT,ShiftTracker,guard
from compare_resolution import score
from vegetation import vegetation
from survive_day.constants import EVAL_SEEDS

OUT = BASE/'course_hunt_01'
CHECK = BASE/'birch_01/check.json'


class FilteredHunter:
    """Frozen controller shared by short tests and any later survival adapter."""
    def __init__(self):
        self.rgb,self.head,self.cutoff = hard.fixed_model(hard.CHECKPOINT)
        _,_,close,cfg = field.load_models()
        self.peak = field.Peak()
        self.tracker = ShiftTracker((self.peak,self.cutoff,close,cfg))

    def choose(self,obs,tick):
        assert set(obs)<={'pov','inventory','equipped_items','life_stats','location_stats'}
        im = np.ascontiguousarray(obs['pov'])
        assert im.shape==(128,128,3)
        x,y,p,kind,_ = score(self.rgb,self.head,im,'native128',self.cutoff)
        reject = vegetation(im,x,y) if p>=self.cutoff else ''
        self.peak.heat = torch.zeros(1,32,32)
        if x>=0 and not reject:
            self.peak.heat[0,y//4,x//4] = p
        low = cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        row,motion = self.tracker.choose(dict(obs,pov=low),tick)
        row.update(native_xy=[x,y],predicted=kind,raw_score=p,reject=reject)
        assert not (reject and row['seen'])
        return row,motion


def manifest():
    check = json.loads(CHECK.read_text())
    assert check['filter']==field.digest(HERE/'vegetation.py')
    assert check['model']==field.digest(hard.CHECKPOINT)==hard.SHA
    assert check['threshold']==.45
    assert not any(v for c in check['labeled'].values() for k,v in c.items() if k.endswith('_lost'))
    ref = json.loads((BASE/'field_03/config.json').read_text())
    files = ref['files']
    assert all(field.digest(ROOT/f)==h for f,h in files.items())
    for f in [CHECK,HERE/'vegetation.py',HERE/'course_hunt.py',ROOT/'upstream/survive_day/constants.py']:
        files[str(f.relative_to(ROOT))] = field.digest(f)
    assert len(set(EVAL_SEEDS))==10
    return dict(ref,files=files,old=[],new=list(EVAL_SEEDS),reference='field_03',
                benchmark=False,supplied_sword=True,filter='vegetation',training=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=EVAL_SEEDS)
    args = parser.parse_args()
    cfg = manifest()
    assert cfg['budget']==field.LIMIT
    if args.worker:
        assert json.loads((OUT/'config.json').read_text())==cfg
        field.NativeField,field.OUT = FilteredHunter,OUT
        return field.run(args.worker)
    guard()
    OUT.mkdir(exist_ok=True)
    path = OUT/'config.json'
    if path.exists():
        assert json.loads(path.read_text())==cfg
    else:
        path.write_text(json.dumps(cfg,indent=2))
    for seed in EVAL_SEEDS:
        guard()
        if (OUT/str(seed)/'result.json').exists():
            print('EXISTS',seed,flush=True)
            continue
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
