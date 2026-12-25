#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_close_factor_02
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING > "$RUN/status.txt"
python -m unittest discover -s tests -p test_close_factor.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_hunt_sampling.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_PAIRED_TRAIN > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/train" --seeds 7900,7901,7902,7903,7904,7905,7906,7907,7908,7909,7910,7911,7912,7913,7914,7915
echo COLLECTING_PAIRED_VALIDATION > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/validation" --seeds 7940,7941,7942,7943,7944,7945,7946,7947
echo COLLECTING_PAIRED_HOLDOUT > "$RUN/status.txt"
python scripts/collect_close_factor.py --run "$RUN" --out "$RUN/holdout" --seeds 7960,7961,7962,7963,7964,7965,7966,7967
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
