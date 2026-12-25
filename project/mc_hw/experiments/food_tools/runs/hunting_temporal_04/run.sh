#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt' ERR
echo TESTING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
python -m compileall -q mc_rl/hunting.py mc_rl/hunt_approach.py scripts/train_hunting_components.py scripts/eval_hunting.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/tests.log 2>&1
echo TRAINING_SIMPLIFIED_APPROACH > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
python scripts/train_hunting_components.py --mode approach --simplify-actions --init /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/components/attack/model.pt --epochs 50 --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/clean_demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/components/approach
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/components/approach/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_APPROACH_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
 exit 0
fi
echo TRAINING_COMBINED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
python scripts/train_hunting_components.py --mode joint --simplify-actions --epochs 35 --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/clean_demos --components /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/components --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_COMBINED_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
 exit 0
fi
echo EVALUATING_CONTROLLED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
python scripts/eval_hunting.py --arena --seeds 2280,2281,2282,2283 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/close_evaluation
python -c "import json;from pathlib import Path;rows=json.loads(Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/close_evaluation/results.json').read_text());valid=[r for r in rows if r['valid_diagnostic']];passed=len(valid)==4 and sum(r['meat_gain']>0 for r in valid)>=2;Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/status.txt
