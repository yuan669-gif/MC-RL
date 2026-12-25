#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_grounding_only_01
export PATH=/home/nxz/.local/share/mamba/envs/mc/bin:$PATH
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_GROUNDING_ONLY > "$RUN/status.txt"
python -m unittest discover -s tests -p test_hunt_grounding.py -v > "$RUN/tests.log" 2>&1
echo TRAINING_GROUNDING_ONLY > "$RUN/status.txt"
python scripts/train_hunt_grounding.py --run "$RUN" --epochs 25
python - "$RUN" <<'PYEND'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);result=json.loads((p/'training/result.json').read_text());status='COMPLETE_GROUNDING_ONLY_PILOT' if result['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT';(p/'status.txt').write_text(status);print(status,flush=True)
PYEND
