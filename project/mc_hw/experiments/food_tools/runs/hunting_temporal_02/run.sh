#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt' ERR
echo TESTING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python -m compileall -q mc_rl/hunting.py scripts/hunting_arena.py scripts/train_hunting.py scripts/collect_hunting.py scripts/eval_hunting.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/tests.log 2>&1
echo COLLECTING_CONTROLLED_SCENES > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/collect_hunting.py --arena --start 2000 --count 24 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/demos
echo TRAINING_BALANCED_TEMPORAL_BC > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/train_hunting.py --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/initial_training
echo COLLECTING_STUDENT_CORRECTIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/collect_hunting.py --arena --start 2040 --count 8 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/demos --student /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/initial_training/hunt.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/runtime/frozen/bc_wood_safety/skills.pt --beta .7
echo TRAINING_CORRECTED_BC > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/train_hunting.py --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/training
echo EVALUATING_CONTROLLED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/eval_hunting.py --arena --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/training/hunt.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/close_evaluation
python -c "import json;from pathlib import Path; rows=json.loads(Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/close_evaluation/results.json').read_text()); valid=[r for r in rows if r['valid_diagnostic']]; passed=len(valid)>=4 and sum(r['meat_gain']>0 for r in valid)>=2; Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL' if valid else 'NO_COVERAGE')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/training/hunt.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_02/status.txt
