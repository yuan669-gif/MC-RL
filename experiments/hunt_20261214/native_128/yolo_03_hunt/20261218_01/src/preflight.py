"""Serial execution preflight for YOLO 03 (read-only, no game)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
B_WEIGHT = N / 'yolo_02' / 'B' / 'B_final.pt'
CROP_WEIGHT = N / 'hunt_crop_01' / 'crop_best.pt'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def running():
    try:
        out = subprocess.check_output(['ps', '-eo', 'pid=,stat=,comm='], text=True)
    except Exception:
        return []
    jobs = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3 or int(parts[0]) == os.getpid() or parts[1].startswith('Z'):
            continue
        if parts[2].startswith(('java', 'python', 'Xvfb')):
            jobs.append(line)
    return jobs


def main():
    free_c = shutil.disk_usage('/mnt/c').free / 2**30
    free_d = shutil.disk_usage('/mnt/d').free / 2**30
    jobs = running()
    import numpy
    import torch
    import cv2
    report = dict(
        c_free_gib=round(free_c, 2), d_free_gib=round(free_d, 2),
        guard_ok=bool(free_c >= 7.0 and not jobs), running_processes=jobs,
        python=sys.version, torch=torch.__version__, numpy=numpy.__version__,
        opencv=cv2.__version__, torch_threads=torch.get_num_threads(),
        weights=dict(B_final=dict(path=str(B_WEIGHT), sha256=sha256(B_WEIGHT)),
                     crop_best=dict(path=str(CROP_WEIGHT), sha256=sha256(CROP_WEIGHT))),
        expected_weights=dict(B_final='42b4aad1eb1f78442c70a8f15a1fcf35ea2731aa11b89bec068529699e581830',
                              crop_best='2721bf5b74141bbd65b93de830b9c99a2098af2a3c9a6d971d52f9ae07dcade4'),
        course_seeds=[11, 23, 47, 83, 149, 211, 307, 401, 503, 607],
        new_maps=dict(train=[9860, 9861, 9862, 9863, 9864, 9865, 9866],
                      cal=[9867, 9868], test=[9869, 9870, 9871]),
        note='new maps checked against existing YOLO/crop manifests; course seeds are diagnostic only',
    )
    report['weights_match'] = all(
        report['weights'][k]['sha256'] == v for k, v in report['expected_weights'].items())
    (RUN / 'preflight.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['guard_ok']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
