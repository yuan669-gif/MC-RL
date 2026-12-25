"""Isolate the verifier change. Same 0.45 threshold and ShiftTracker as field_02."""
import argparse
import json
import shutil
import subprocess
import sys
import field_transfer as prev
from field_transfer import field,BASE,ROOT,HERE,guard,SEEDS
from native_rgb import load_native

OUT = BASE/'field_03'
CHECKPOINT = BASE/'hard_01/candidate.pt'
SHA = '8ce75b643495e9a8e5bab9375bd3f12f8f45b00669befd08246a748e27551204'


def fixed_model(path):
    rgb,cls,t = load_native(path)
    assert t==.5 and rgb.alpha==.18
    return rgb,cls,.45


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=SEEDS)
    args = parser.parse_args()
    ref = json.loads((BASE/'field_02/config.json').read_text())
    assert all(field.digest(ROOT/f)==h for f,h in ref['files'].items())
    assert field.digest(CHECKPOINT)==SHA
    assert field.LIMIT==ref['budget'] and prev.TIMEOUT==ref['timeout']
    field.OUT,field.CHECKPOINT,field.FieldTracker = OUT,CHECKPOINT,prev.ShiftTracker
    field.load_native = fixed_model
    files = dict(ref['files'])
    for f in (CHECKPOINT,HERE/'field_hard.py'):
        files[str(f.relative_to(ROOT))] = field.digest(f)
    cfg = dict(ref,files=files,threshold=.45,reference='field_02',ground=False,temporal=False)
    if args.worker:
        assert cfg==json.loads((OUT/'config.json').read_text())
        return field.run(args.worker)
    guard()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    for seed in SEEDS:
        guard()
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        guard()
        print('CLOSED',seed,flush=True)


if __name__=='__main__':
    main()
