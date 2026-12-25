#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_close_control_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_CLOSE_CONTROL > "$RUN/status.txt"
python -m unittest discover -s tests -p test_close_control.py -v > "$RUN/tests.log" 2>&1
echo COLLECTING_CLOSE_TRAIN > "$RUN/status.txt"
python scripts/collect_close_control.py --run "$RUN" --out "$RUN/train" --seeds 7500,7501,7502,7503,7504,7505,7506,7507
echo COLLECTING_CLOSE_VALIDATION > "$RUN/status.txt"
python scripts/collect_close_control.py --run "$RUN" --out "$RUN/validation" --seeds 7530,7531,7532,7533
echo TRAINING_CLOSE_CONTROL > "$RUN/status.txt"
python scripts/train_close_control.py --run "$RUN" --epochs 30
if [ "$(cat "$RUN/training/gate.txt")" = PASS ]; then
 python scripts/eval_close_control.py --run "$RUN"
else
 echo COMPLETE_NEEDS_CLOSE_CONTROL_IMPROVEMENT > "$RUN/status.txt"
fi
