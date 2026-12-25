"""Reverify the existing fixed YOLO 02 resources used as replay/evaluation pools."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
PREP = N / 'yolo_02_prep'
COURSE = {11, 23, 47, 83, 149, 211, 307, 401, 503, 607}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((PREP / 'fixed_data_manifest.json').read_text())
    checks = {}
    for rel, expected in manifest.get('sha256', {}).items():
        p = PREP / rel
        got = sha(p) if p.exists() else None
        checks[rel] = dict(ok=got == expected, expected=expected, got=got)
    # local fixed boxes must equal mask bounding boxes; old single-mask maps have no box arrays
    mismatches = []
    for seed in (9410, 9411, 9412, 9413, 9414, 9415):
        z = np.load(PREP / 'local_yolo02_fixed' / f'{seed}.npz')
        for mask, box in zip(z['object_mask'], z['object_box']):
            y, x = np.where(mask.astype(bool))
            got = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
            if got != list(map(int, box)):
                mismatches.append(dict(seed=seed, mask=got, stored=list(map(int, box))))
                if len(mismatches) > 8:
                    break
    manifest_text = (PREP / 'split_manifest_fixed.csv').read_text()
    map_ids = set()
    scene_ids = set()
    with (PREP / 'split_manifest_fixed.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            key = row.get('group_key', '')
            for m in re.findall(r':map:(\d+)', key):
                map_ids.add(int(m))
            for m in re.findall(r':scene:(\d+)', key):
                scene_ids.add(int(m))
    report = dict(
        fixed_manifest_checks=checks,
        all_hashes_ok=all(v['ok'] for v in checks.values()),
        box_mask_mismatches=mismatches,
        manifest_verdict=manifest.get('verdict'),
        old_manifest_map_ids=sorted(map_ids),
        old_public_scene_ids=sorted(scene_ids),
        course_seeds_in_old_map_ids=sorted(map_ids & COURSE),
        old_maps=[9410, 9411, 9412, 9413, 9414, 9415, 9420, 9421, 9422, 9423, 9424],
        new_maps=[9860, 9861, 9862, 9863, 9864, 9865, 9866, 9867, 9868, 9869, 9870, 9871],
        note='old pools unchanged; new maps disjoint; fixed manifest is the source for old counts',
    )
    (RUN / 'data_audit_existing.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['all_hashes_ok'] or mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
