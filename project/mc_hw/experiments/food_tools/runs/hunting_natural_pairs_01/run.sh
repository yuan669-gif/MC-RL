#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_pairs_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_NATURAL_PAIRS > "$RUN/status.txt"
python -m unittest discover -s tests -p test_natural_pairs.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_render_grounding.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_ADDITIONAL_NATURAL_TRAIN > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/train" --stage natural --seeds 6760,6761,6762,6763 --poses 40
echo COLLECTING_ADDITIONAL_NATURAL_VALIDATION > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/validation" --stage natural --seeds 6790,6791 --poses 40
echo TRAINING_NATURAL_PAIRED_GROUNDING > "$RUN/status.txt"
if [ ! -f "$RUN/training/selection.json" ]; then
 python scripts/train_natural_pairs.py --run "$RUN" --epochs 25
fi
echo COLLECTING_FRESH_NATURAL_TEST > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/fresh_test" --stage natural --seeds 6840,6841,6842,6843 --poses 40
echo EVALUATING_NATURAL_PAIRS > "$RUN/status.txt"
python scripts/train_natural_pairs.py --run "$RUN" --evaluate
