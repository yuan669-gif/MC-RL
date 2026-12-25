#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_close_factor_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_CLOSE_FACTOR > "$RUN/status.txt"
python -m unittest discover -s tests -p test_close_factor.py -v > "$RUN/tests.log" 2>&1
echo COLLECTING_CLOSE_FACTOR_TRAIN > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/train" --seeds 7700,7701,7702,7703,7704,7705,7706,7707,7708,7709,7710,7711
echo COLLECTING_CLOSE_FACTOR_VALIDATION > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/validation" --seeds 7740,7741,7742,7743
echo COLLECTING_CLOSE_FACTOR_HOLDOUT > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/holdout" --seeds 7760,7761,7762,7763
echo TRAINING_CLOSE_FACTOR > "$RUN/status.txt"
python scripts/train_close_factor.py --run "$RUN" --epochs 30
if [ "$(cat "$RUN/training/gate.txt")" = PASS ]; then
 python scripts/eval_close_factor.py --run "$RUN"
else
 echo COMPLETE_NEEDS_CLOSE_FACTOR_IMPROVEMENT > "$RUN/status.txt"
fi
