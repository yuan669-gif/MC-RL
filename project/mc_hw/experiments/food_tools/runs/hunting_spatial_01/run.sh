#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt' ERR
echo TESTING_SPATIAL_CONTROL > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python -m compileall -q mc_rl/hunt_spatial.py scripts/collect_hunt_spatial.py scripts/train_hunt_spatial.py scripts/eval_hunt_spatial.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/tests.log 2>&1
echo COLLECTING_SPATIAL_TRAIN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/collect_hunt_spatial.py --start 2800 --count 16 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/spatial_train
echo COLLECTING_FIXED_SPATIAL_VALIDATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/collect_hunt_spatial.py --start 2840 --count 8 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/spatial_validation
echo TRAINING_SPATIAL_LOCALIZATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/train_hunt_spatial.py --train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/spatial_train --validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/spatial_validation --baseline /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/baseline/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_SPATIAL_MODEL_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
 exit 0
fi
echo EVALUATING_BASELINE_MATCHED_BUDGET > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/eval_hunt_spatial.py --baseline --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/baseline_evaluation --seeds 2280,2281,2282,2283
echo EVALUATING_SPATIAL_CONTROL > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/eval_hunt_spatial.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/close_evaluation --seeds 2280,2281,2282,2283
echo EVALUATING_BASELINE_FRESH > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/eval_hunt_spatial.py --baseline --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/baseline/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/baseline_fresh_evaluation --seeds 2880,2881,2882,2883
echo EVALUATING_SPATIAL_FRESH > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/eval_hunt_spatial.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/fresh_evaluation --seeds 2880,2881,2882,2883
python -c "import json;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01');rows=json.loads((r/'close_evaluation/results.json').read_text())+json.loads((r/'fresh_evaluation/results.json').read_text());passed=sum(x['meat_gain']>0 for x in rows)>=4 and sum(x['out_of_reach_attacks'] for x in rows)<=max(1,.25*sum(x['attacks'] for x in rows));(r/'diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_SPATIAL_CONTROL_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
python scripts/eval_spatial_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/status.txt
