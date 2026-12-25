#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt' ERR
echo TESTING_BACKGROUND_AND_CENTER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/tests.log 2>&1
echo TRAINING_NATURAL_BACKGROUND_NEGATIVES > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt
python scripts/train_hunt_detector.py --spatial-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/spatial_train --spatial-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/spatial_validation --reference-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/reference_train --reference-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/reference_validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/baseline/baseline.pt --mask-checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/baseline/mask.pt --init /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/baseline/detector.pt --background-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/background/train.npz --background-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/background/validation.npz --controller-version 2 --lr 0.0001 --epoch-offset 42 --epochs 30 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_BACKGROUND_GENERALIZATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt
 exit 0
fi
echo EVALUATING_FLAT_REGRESSION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_NATURAL_BACKGROUND_AND_CENTER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03/natural_evaluation --horizon 24000 --seeds 1012,1410,3400,3401,3402,3403,3500,3501
python scripts/background_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_03
