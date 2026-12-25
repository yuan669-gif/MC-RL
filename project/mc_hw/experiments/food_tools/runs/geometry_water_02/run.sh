#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/status.txt' ERR
echo EVALUATING_CONTROL > /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/original.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/control --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo EVALUATING_TRAINED > /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/geometry_train_01/training/skills_geometry.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/geometry_water_02/status.txt
