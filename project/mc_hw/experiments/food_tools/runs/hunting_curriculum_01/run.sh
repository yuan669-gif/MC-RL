#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_curriculum_01
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING > "$RUN/status.txt"
python -m unittest discover -s tests -p test_hunt_curriculum.py -v > "$RUN/tests.log" 2>&1
echo COLLECTING_NATURAL_TRAIN > "$RUN/status.txt"
python scripts/collect_hunt_curriculum.py --out "$RUN/train" --seeds 5000,5001,5002,5003,5004,5005,5006,5007,5008,5009,5010,5011
echo COLLECTING_NATURAL_VALIDATION > "$RUN/status.txt"
python scripts/collect_hunt_curriculum.py --out "$RUN/validation" --seeds 5100,5101,5102,5103
echo COLLECTING_NATURAL_HOLDOUT > "$RUN/status.txt"
python scripts/collect_hunt_curriculum.py --out "$RUN/test" --seeds 5200,5201,5202,5203
echo TRAINING_GROUNDING_AND_CLOSE_BC > "$RUN/status.txt"
python scripts/train_hunt_curriculum.py --run "$RUN" --epochs 25
echo CHECKING_GROUNDING_GATE > "$RUN/status.txt"
python scripts/eval_hunt_curriculum.py --run "$RUN"
