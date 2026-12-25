#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_pursuit_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_FOLLOWUP_PURSUIT > "$RUN/status.txt"
python -m unittest discover -s tests -p test_followup.py -v > "$RUN/tests.log" 2>&1
python -m unittest discover -s tests -p test_dynamic_grounding.py -v >> "$RUN/tests.log" 2>&1
python scripts/eval_pursuit_grounding.py --run "$RUN"
