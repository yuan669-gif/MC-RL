#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt' ERR
echo TESTING_CANDIDATE_VERIFIER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/tests.log 2>&1
echo TRAINING_CANDIDATE_VERIFIER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/train_hunt_verifier.py --data /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/data --base-checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline/detector.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/training --epochs 80
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_CANDIDATE_VERIFIER_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
 exit 0
fi
echo EVALUATING_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_BASELINE_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline/detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline_evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_BASELINE_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline/detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline_distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
echo EVALUATING_NATURAL_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/natural_evaluation --horizon 24000 --seeds 1012,1410,3900,3901,3902,3903
echo EVALUATING_BASELINE_NATURAL_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline/detector.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01/baseline_natural_evaluation --horizon 24000 --seeds 1012,1410,3900,3901,3902,3903
python scripts/verifier_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_verifier_01
