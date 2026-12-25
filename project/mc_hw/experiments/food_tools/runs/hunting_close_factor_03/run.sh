#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_close_factor_03
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING > "$RUN/status.txt"
python -m unittest discover -s tests -p "test_*sampling.py" -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_close_factor.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_HARD_TRAIN > "$RUN/status.txt"
python scripts/collect_factor_hard.py --run "$RUN" --out "$RUN/train" --seeds 8000,8001,8002,8003,8004,8005,8006,8007,8008,8009,8010,8011
echo COLLECTING_HARD_VALIDATION > "$RUN/status.txt"
python scripts/collect_factor_hard.py --run "$RUN" --out "$RUN/validation" --seeds 8040,8041,8042,8043,8044,8045,8046,8047
echo COLLECTING_HARD_HOLDOUT > "$RUN/status.txt"
python scripts/collect_factor_hard.py --run "$RUN" --out "$RUN/holdout" --seeds 8060,8061,8062,8063,8064,8065,8066,8067
echo AUDITING_DATA > "$RUN/status.txt"
python scripts/check_factor_data.py --run "$RUN"
if [ "$(cat "$RUN/data_gate.txt")" != PASS ]; then
 echo COMPLETE_NEEDS_SAMPLING_IMPROVEMENT > "$RUN/status.txt"
 exit 0
fi
echo TRAINING_CLOSE_FACTOR > "$RUN/status.txt"
python scripts/train_close_factor.py --run "$RUN" --epochs 30
if [ "$(cat "$RUN/training/gate.txt")" = PASS ]; then
 python scripts/eval_close_factor.py --run "$RUN"
else
 echo COMPLETE_NEEDS_CLOSE_FACTOR_IMPROVEMENT > "$RUN/status.txt"
fi
