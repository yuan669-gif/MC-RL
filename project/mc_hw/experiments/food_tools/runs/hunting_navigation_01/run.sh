#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt' ERR
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/scripts
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime
echo TESTING_NAVIGATION_CONTROL > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/tests.log 2>&1
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/scripts
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime
echo EVALUATING_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/navigation.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/navigation.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime/scripts
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime
echo EVALUATING_BASELINE_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/previous.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_evaluation --seeds 2280,2281,2282,2283,2880,2881,2882,2883 
echo EVALUATING_BASELINE_DISTRACTOR_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_hunt_detection.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/previous.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_distractor_evaluation --seeds 3100,3101,3102,3103 --distractors
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/scripts
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime
echo EVALUATING_NATURAL_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/navigation.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/natural_evaluation --horizon 24000 --seeds 3900,3902,4000,4001,4002,4003
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime/scripts
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime
echo EVALUATING_BASELINE_NATURAL_EVALUATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/status.txt
python scripts/eval_detection_natural.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/weights/previous.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/baseline_natural_evaluation --horizon 24000 --seeds 3900,3902,4000,4001,4002,4003
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01/runtime/scripts
python scripts/navigation_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_01
