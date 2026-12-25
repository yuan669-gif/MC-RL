#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt' ERR
echo TESTING_HIGH_FREQUENCY_DETECTION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/tests.log 2>&1
python -c "import torch;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01');d=torch.load(r/'baseline/mask.pt',map_location='cpu');d['baseline_checkpoint']=str(r/'baseline/model.pt');torch.save(d,r/'baseline/mask.pt')"
echo TRAINING_RGB_DETECTOR > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/train_hunt_detector.py --spatial-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/spatial_train --spatial-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/spatial_validation --reference-train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/reference_train --reference-validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/reference_validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/model.pt --mask-checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/mask.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/training --epochs 50
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_DETECTOR_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
 exit 0
fi
echo EVALUATING_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883  
echo EVALUATING_BASELINE_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline_evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 --baseline 
echo EVALUATING_MASK_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/mask.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/mask_evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883  
echo EVALUATING_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/distractor_evaluation --seeds 3100,3101,3102,3103  --distractors
echo EVALUATING_BASELINE_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline_distractor_evaluation --seeds 3100,3101,3102,3103 --baseline --distractors
echo EVALUATING_MASK_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/status.txt
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/baseline/mask.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01/mask_distractor_evaluation --seeds 3100,3101,3102,3103  --distractors
python scripts/detection_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_detection_01
