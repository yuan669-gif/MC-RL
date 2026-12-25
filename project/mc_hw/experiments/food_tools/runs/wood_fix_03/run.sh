#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/status.txt' ERR
echo EVALUATING_DEVELOPMENT > /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/original.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/development --seeds 1012,1013,1014 --action-repeat 1 --horizon 24000 --workers 1 --record
echo EVALUATING_RETEST > /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/original.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/validation --seeds 1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
python /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/summarize.py
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/wood_fix_03/status.txt
