#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt' ERR
echo TESTING_GROUND_HUNTING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/tests.log 2>&1
echo COLLECTING_NATURAL_TRAIN_LABELS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python scripts/collect_natural_hunt_labels.py --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/natural_train --start 3600 --count 8
echo COLLECTING_NATURAL_VALIDATION_LABELS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python scripts/collect_natural_hunt_labels.py --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/natural_validation --start 3640 --count 4
if ! python scripts/natural_label_coverage.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04; then
 echo COMPLETE_NEEDS_NATURAL_LABEL_COVERAGE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
 exit 0
fi
echo TRAINING_NATURAL_POSITIVES_AND_BACKGROUNDS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python scripts/train_hunt_detector.py --spatial-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/spatial_train --spatial-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/spatial_validation --reference-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/reference_train --reference-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/reference_validation --natural-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/natural_train --natural-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/natural_validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/baseline/baseline.pt --mask-checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/baseline/mask.pt --init /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/baseline/detector.pt --background-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/background/train.npz --background-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/background/validation.npz --controller-version 3 --lr 0.0001 --epoch-offset 64 --epochs 30 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_NATURAL_DETECTOR_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
 exit 0
fi
echo EVALUATING_GROUND_FLAT_REGRESSION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_GROUND_NATURAL_FLOW > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04/natural_evaluation --horizon 24000 --seeds 1012,1410,3400,3401,3700,3701,3702,3703
python scripts/ground_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_04
