#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_hard_terrain_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_HARD_TERRAIN > "$RUN/status.txt"
python -m unittest discover -s tests -p test_hard_terrain.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_local_species.py -v >> "$RUN/tests.log" 2>&1
echo COLLECTING_CONTROLLED_HARD_TRAIN > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_hard/train" --stage hard --seeds 7200,7201,7202,7203 --poses 60
echo COLLECTING_REAL_NATURAL_TRAIN > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_natural/train" --stage natural --seeds 7100,7101 --poses 40
echo COLLECTING_CONTROLLED_HARD_VALIDATION > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_hard/validation" --stage hard --seeds 7230,7231 --poses 60
echo COLLECTING_REAL_NATURAL_VALIDATION > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_natural/validation" --stage natural --seeds 7130,7131 --poses 40
echo TRAINING_HARD_TERRAIN > "$RUN/status.txt"
if [ ! -f "$RUN/training/selection.json" ]; then
 python scripts/train_hard_terrain.py --run "$RUN" --epochs 25
fi
echo COLLECTING_FRESH_REAL_NATURAL_TEST > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_natural/fresh_test" --stage natural --seeds 7160,7161,7162,7163 --poses 40
echo COLLECTING_FRESH_CONTROLLED_TEST > "$RUN/status.txt"
python scripts/collect_hard_terrain.py --out "$RUN/additional_hard/fresh_test" --stage hard --seeds 7260,7261 --poses 60
echo EVALUATING_HARD_TERRAIN > "$RUN/status.txt"
python scripts/train_hard_terrain.py --run "$RUN" --evaluate
