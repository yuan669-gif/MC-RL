#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/runtime:/home/nxz/mc_hw
export OMP_NUM_THREADS=1
cd /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/runtime
trap 'echo FAILED > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt' ERR
echo TESTING > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python -m unittest discover -s /home/nxz/AI_homework/524030910030/524030910030/code/tests -v > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/tests.log 2>&1
echo CHECKING_MEAL > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/check_meal.py --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_20261127/model/skills_food.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/meal_diagnostic.json
echo COLLECTING_ARMED_HUNT > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/collect_food_v2.py --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/teacher --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_20261127/model/skills_food.pt --start 1300 --count 12 --beta 1
echo TRAINING_ROUND1 > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/train_food.py --demos /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/teacher/hunt_*.npz --base /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_20261127/model/skills_food.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/round1
echo COLLECTING_CORRECTIONS > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/collect_food_v2.py --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/corrections --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/round1/skills_food.pt --start 1320 --count 6 --beta 0.6
echo TRAINING_ROUND2 > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/train_food.py --demos /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/teacher/hunt_*.npz /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/corrections/hunt_*.npz --base /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/round1/skills_food.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/model
echo HUNT_DIAGNOSTIC > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/collect_food_v2.py --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/hunt_diagnostic --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/model/skills_food.pt --start 1340 --count 3 --beta 0
echo EVALUATING > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
python scripts/eval_skills.py --checkpoint /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/model/skills_food.pt --out /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/evaluation --seeds 1012,1013,1014 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/AI_homework/524030910030/524030910030/results/retrain_food_v2_20261127/status.txt
