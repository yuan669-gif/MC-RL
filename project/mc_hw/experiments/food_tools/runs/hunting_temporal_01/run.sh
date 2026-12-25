#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/runtime
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt' ERR
echo TESTING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/tests.log 2>&1
echo COLLECTING_CURRICULUM > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/collect_hunting.py --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/demos --count 12
echo TRAINING_TEMPORAL_BC > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/train_hunting.py --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/initial_training
echo COLLECTING_STUDENT_CORRECTIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/collect_hunting.py --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/demos --start 1720 --count 6 --student /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/initial_training/hunt.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/runtime/frozen/bc_wood_safety/skills.pt --beta .7
echo TRAINING_CORRECTED_BC > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/train_hunting.py --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/training
echo EVALUATING_CLOSE_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/eval_hunting.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/training/hunt.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/close_evaluation
echo CHECKING_MEAL > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/check_meal.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/meal_diagnostic.json
python -c "import json; from pathlib import Path; rows=json.loads(Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/close_evaluation/results.json').read_text()); passed=any(r['student_started'] and r['meat_gain']>0 for r in rows); Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/training/hunt.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_01/status.txt
