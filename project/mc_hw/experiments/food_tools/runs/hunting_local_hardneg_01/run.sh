#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_local_hardneg_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_LOCAL_VERIFIER > "$RUN/status.txt"
python -m unittest discover -s tests -p test_local_grounding.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_render_grounding.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_HARD_BACKGROUND_TRAIN > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/train" --stage natural --seeds 6900,6901,6902,6903,6904,6905 --poses 40
echo COLLECTING_HARD_BACKGROUND_VALIDATION > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/validation" --stage natural --seeds 6930,6931 --poses 40
echo MINING_AND_TRAINING_LOCAL_VERIFIER > "$RUN/status.txt"
if [ ! -f "$RUN/training/selection.json" ]; then
 python scripts/train_local_grounding.py --run "$RUN" --epochs 30
fi
echo COLLECTING_FRESH_LOCAL_TEST > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/fresh_test" --stage natural --seeds 6960,6961,6962,6963 --poses 40
echo EVALUATING_LOCAL_VERIFIER > "$RUN/status.txt"
python scripts/train_local_grounding.py --run "$RUN" --evaluate
