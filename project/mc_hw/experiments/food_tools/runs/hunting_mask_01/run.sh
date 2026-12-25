#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt' ERR
echo TESTING_MASK_POLICY > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/tests.log 2>&1
echo PREPARING_MASKS_AND_TRAINING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
python scripts/train_hunt_mask.py --train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/train --validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/baseline/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/training --epochs 40
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_MASK_MODEL_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
 exit 0
fi
echo EVALUATING_MASK_POLICY > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883
echo EVALUATING_FROZEN_BASELINE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/baseline_evaluation --baseline --seeds 2280,2281,2282,2283,2880,2881,2882,2883
echo EVALUATING_MASK_DISTRACTORS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/status.txt
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/distractor_evaluation --distractors --seeds 3100,3101,3102,3103
python scripts/eval_hunt_mask.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01/baseline_distractor_evaluation --baseline --distractors --seeds 3100,3101,3102,3103
python scripts/mask_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_mask_01
