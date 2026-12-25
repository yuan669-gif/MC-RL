#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt' ERR
echo TESTING > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt
python -m compileall -q mc_rl scripts
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/tests.log 2>&1
echo TRAINING_REFERENCE_BC > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt
python scripts/train_reference_bc.py --demos /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/demos/wood_*.npz /home/nxz/mc_hw/experiments/food_tools/runs/third_log_train_01/demos/wood_*.npz /home/nxz/mc_hw/experiments/food_tools/runs/tree_recovery_train_02/demos/wood_*.npz --base /home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01/model/skills_underside.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/training
echo EVALUATING_CONTROL > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/tree_coordinates_train_01/model/skills_underside.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/control --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo EVALUATING_REFERENCE_BC > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/training/skills_reference_bc.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/status.txt
