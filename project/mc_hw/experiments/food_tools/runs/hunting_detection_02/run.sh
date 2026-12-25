#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt' ERR
echo TESTING_CONTINUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/tests.log 2>&1
echo FINETUNING_DETECTOR_20_EPOCHS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/train_hunt_detector.py --spatial-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/spatial_train --spatial-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/spatial_validation --reference-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/reference_train --reference-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/reference_validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/model.pt --mask-checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/mask.pt --init /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/selected_detector.pt --lr 0.0001 --epoch-offset 31 --epochs 20 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/training/gate.txt)" != PASS ]; then
 echo COMPLETE_CONTINUATION_GATE_NOT_PASSED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
 exit 0
fi
echo EVALUATING_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_SELECTED_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/selected_detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/selected_evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_SELECTED_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/selected_detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/selected_distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_FRESH_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/fresh_evaluation --seeds 3200,3201,3202,3203 
echo EVALUATING_SELECTED_FRESH_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/baseline/selected_detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02/selected_fresh_evaluation --seeds 3200,3201,3202,3203 
python scripts/continuation_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_02
