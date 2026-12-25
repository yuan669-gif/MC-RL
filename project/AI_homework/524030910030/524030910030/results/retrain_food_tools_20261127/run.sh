#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/runtime:/home/nxz/mc_hw
export OMP_NUM_THREADS=1
cd /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/runtime
trap 'echo FAILED > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt' ERR
echo COLLECTING > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt
python scripts/collect_wood.py --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/demos
echo TRAINING_WOOD > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt
python scripts/train_wood.py --demos /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/demos/wood_*.npz --init /home/nxz/AI_homework/524030910030/524030910030/weights/best.pt --survival /home/nxz/AI_homework/524030910030/524030910030/weights/best.pt --run /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/model --epochs 35
echo TRAINING_DETECTOR > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt
python scripts/train_trunk_detector.py --replay-root /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/demos --base /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/model/skills.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/model/skills_visual.pt
echo EVALUATING > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/model/skills_visual.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/evaluation --seeds 1012,1013,1014 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_tools_20261127/status.txt
