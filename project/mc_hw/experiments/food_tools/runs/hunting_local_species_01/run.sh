#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_local_species_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_LOCAL_SPECIES > "$RUN/status.txt"
python -m unittest discover -s tests -p test_local_species.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_local_grounding.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_SPECIES_TRAIN > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/train" --stage natural --seeds 7000,7001,7002,7003 --poses 40
echo COLLECTING_SPECIES_VALIDATION > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/validation" --stage natural --seeds 7030,7031 --poses 40
echo TRAINING_LOCAL_SPECIES > "$RUN/status.txt"
if [ ! -f "$RUN/training/selection.json" ]; then
 python scripts/train_local_species.py --run "$RUN" --epochs 30
fi
echo COLLECTING_FRESH_SPECIES_TEST > "$RUN/status.txt"
python scripts/collect_render_grounding.py --out "$RUN/additional/fresh_test" --stage natural --seeds 7060,7061,7062,7063 --poses 40
echo EVALUATING_LOCAL_SPECIES > "$RUN/status.txt"
python scripts/train_local_species.py --run "$RUN" --evaluate
