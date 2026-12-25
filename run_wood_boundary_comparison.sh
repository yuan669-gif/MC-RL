#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/2027-1/AI/Assignment2
source /home/nxz/mc_hw/activate_mc.sh

boundary=diagnostics/wood_pairs_boundary_20261211
run=experiments/wood_spatial_boundary_20261211
test -s "$boundary/complete.json"
test -s "$boundary/selected_index.json"

# Sequential runs keep the CPU workload bounded. The trainer fixes the seed,
# split, and full epoch budget for each arm independently.
python -u train_spatial_wood.py --out "$run/center32" --boundary "$boundary" --reach-view center32 --epochs 25
python -u train_spatial_wood.py --out "$run/full64" --boundary "$boundary" --reach-view full64 --epochs 25
cmp "$run/center32/data_index.json" "$run/full64/data_index.json"
python - "$run" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
arms = {}
for name in ('center32', 'full64'):
    arms[name] = json.loads((root / name / 'complete.json').read_text())
    assert arms[name]['epochs'] == 25
result = {'arms': arms, 'same_data_index': True,
          'eligible_arms': [name for name, value in arms.items() if value['accepted_offline']]}
temp = root / 'comparison.tmp'
temp.write_text(json.dumps(result, indent=2))
temp.replace(root / 'comparison.json')
print('BOUNDARY_COMPARISON_COMPLETE', result['eligible_arms'], flush=True)
PY
