#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt' ERR
echo TESTING_EVIDENCE_GUARD > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python -m compileall -q mc_rl/hunting.py mc_rl/hunt_guard.py scripts/collect_hunt_evidence.py scripts/train_hunt_evidence.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/tests.log 2>&1
echo COLLECTING_HARD_NEGATIVES > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/collect_hunt_evidence.py --start 2600 --count 12 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evidence_train
echo COLLECTING_FIXED_EVIDENCE_VALIDATION > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/collect_hunt_evidence.py --start 2640 --count 12 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evidence_validation
python -c "import json;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06');tr=json.loads((r/'evidence_train/diagnostics.json').read_text());va=json.loads((r/'evidence_validation/diagnostics.json').read_text());passed=sum(x['ready_positives'] for x in tr)>=12 and sum(x['ready_positives'] for x in va)>=4 and sum(x['near_misaligned_negatives'] for x in tr)>=24;(r/'evidence_data_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evidence_data_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HARD_NEGATIVE_DATA > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
 exit 0
fi
echo TRAINING_VISIBILITY_AND_ATTACK_EVIDENCE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/train_hunt_evidence.py --train /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evidence_train --validation /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evidence_validation --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/model_tracking.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_EVIDENCE_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
 exit 0
fi
echo EVALUATING_GUARDED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/eval_hunting.py --arena --seeds 2280,2281,2282,2283 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/close_evaluation
echo EVALUATING_FRESH_GUARDED_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/eval_hunting.py --arena --seeds 2680,2681,2682,2683 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/training/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/fresh_evaluation
python -c "import json;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06');rows=json.loads((r/'close_evaluation/results.json').read_text())+json.loads((r/'fresh_evaluation/results.json').read_text());passed=sum(x['meat_gain']>0 for x in rows)>=4 and sum(x['out_of_reach_attacks'] for x in rows)<=max(1,.25*sum(x['attacks'] for x in rows));(r/'diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_06/status.txt
