#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt' ERR
echo TESTING_PICKUP_FIX > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/tests_resume.log 2>&1
echo VERIFYING_SINGLE_PICKUP > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/collect_hunting.py --arena --only-kind pickup --retry-empty --start 2202 --count 1 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/raw_demos
python -c "import json;from pathlib import Path;from mc_rl.hunt_quality import assess;import numpy as np;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03');row=next(x for x in json.loads((r/'raw_demos/diagnostics.json').read_text()) if x['seed']==2202);f=r/'raw_demos/hunt_2202.npz';passed=f.exists() and assess(np.load(f)['labels'],'pickup',row['meat'])['accepted'];(r/'single_pickup_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/single_pickup_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_PICKUP_EXPERT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
 exit 0
fi
echo COLLECTING_MISSING_TRAIN_PICKUP > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/collect_hunting.py --arena --only-kind pickup --retry-empty --start 2200 --count 24 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/raw_demos
echo COLLECTING_MISSING_VALIDATION_PICKUP > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/collect_hunting.py --arena --only-kind pickup --retry-empty --start 2240 --count 12 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/raw_demos
echo FILTERING_DEMONSTRATIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/prepare_hunting.py --source /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/raw_demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/clean_demos --split /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/split.json
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/clean_demos/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_DEMONSTRATIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
 exit 0
fi
echo TRAINING_APPROACH_COMPONENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/train_hunting_components.py --mode approach --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/clean_demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/components/approach
echo TRAINING_ATTACK_COMPONENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/train_hunting_components.py --mode attack --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/clean_demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/components/attack
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/components/approach/gate.txt)" != PASS ] || [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/components/attack/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_COMPONENT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
 exit 0
fi
echo TRAINING_COMBINED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/train_hunting_components.py --mode joint --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/clean_demos --components /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/components --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_COMBINED_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
 exit 0
fi
echo EVALUATING_CONTROLLED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/eval_hunting.py --arena --seeds 2280,2281,2282,2283 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/close_evaluation
python -c "import json;from pathlib import Path;rows=json.loads(Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/close_evaluation/results.json').read_text());valid=[r for r in rows if r['valid_diagnostic']];passed=len(valid)==4 and sum(r['meat_gain']>0 for r in valid)>=2;Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_03/status.txt
