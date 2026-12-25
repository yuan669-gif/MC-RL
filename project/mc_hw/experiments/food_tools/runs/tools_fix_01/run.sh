#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/status.txt' ERR
echo TOOL_DIAGNOSTIC > /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/status.txt
python scripts/check_tools.py --checkpoint weights/original.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/diagnostic
echo EVALUATING > /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/status.txt
python scripts/eval_skills.py --checkpoint weights/original.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/evaluation --seeds 1012,1013,1014 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/tools_fix_01/status.txt
