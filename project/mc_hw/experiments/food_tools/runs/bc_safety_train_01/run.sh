#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt' ERR
echo TESTING > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/tests.log 2>&1
echo COLLECTING_SAFETY_CORRECTIONS > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
python scripts/collect_bc_safety.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/bc_safety_candidate.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/demos
echo TRAINING_BC > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
python scripts/train_bc_safety.py --demos /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/demos/wood_*.npz --base /home/nxz/mc_hw/experiments/food_tools/weights/bc_safety_candidate.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/training
echo EVALUATING_NO_SAFETY > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
cd /home/nxz/mc_hw/experiments/food_tools/runs/reference_bc_01/runtime
PYTHONPATH=$PWD python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/bc_safety_candidate.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/no_safety --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
cd /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/runtime
echo EVALUATING_SAFETY_ONLY > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/weights/bc_safety_candidate.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/safety_only --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo EVALUATING_TRAINED > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/training/skills_bc_safety.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/bc_safety_train_01/status.txt
