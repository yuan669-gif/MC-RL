#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/status.txt' ERR
echo TESTING_NATURAL_FLOW > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/tests.log 2>&1
echo MOCK_FULL_CHAIN_SMOKE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/weights/detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/mock_smoke --mock --horizon 80 --seeds 99
echo EVALUATING_NATURAL_FULL_CHAIN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/weights/detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01/evaluation --horizon 24000 --seeds 1012,1410,3400,3401,3402,3403
python scripts/natural_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_natural_01
