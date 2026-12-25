#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt' ERR
echo TESTING_TRACKING > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python -m compileall -q mc_rl/hunt_tracking.py mc_rl/hunting.py mc_rl/task_env.py scripts/collect_hunting.py scripts/train_hunting_components.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/tests.log 2>&1
python scripts/package_hunt_tracking.py --source /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_04/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/tracking_only/model.pt
echo EVALUATING_TRACKING_ONLY > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/eval_hunting.py --arena --seeds 2280,2281 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/tracking_only/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/tracking_only/evaluation
echo COLLECTING_POST_ATTACK_CORRECTIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/collect_hunting.py --arena --only-kind animal --start 2400 --count 24 --student /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/tracking_only/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/runtime/frozen/bc_wood_safety/skills.pt --recovery-corrections --beta .7 --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/raw_demos
echo FILTERING_RECOVERY_DEMONSTRATIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/prepare_hunting.py --source /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/raw_demos --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/clean_demos --split /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/split.json
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/clean_demos/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_DEMONSTRATIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
 exit 0
fi
python -c "import json,numpy as np;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/clean_demos');rows=json.loads((r/'quality_report.json').read_text());n=sum(float(np.load(r/'train'/('hunt_%s.npz'%x['seed']))['post_attack'].sum()) for x in rows if x['partition']=='train' and x['accepted'] and x['seed']>=2400);(r/'recovery_gate.txt').write_text('PASS' if n>=12 else 'FAIL');(r/'recovery_summary.json').write_text(json.dumps(dict(accepted_post_attack_samples=n)))"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/clean_demos/recovery_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_RECOVERY_DEMONSTRATIONS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
 exit 0
fi
echo TRAINING_POST_ATTACK_RECOVERY > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/train_hunting_components.py --mode joint --simplify-actions --recovery-weight 2 --epochs 35 --demos /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/clean_demos --components /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/components --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_COMBINED_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
 exit 0
fi
python scripts/package_hunt_tracking.py --source /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/model.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/model_tracking.pt
echo EVALUATING_RECOVERY_HUNT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/eval_hunting.py --arena --seeds 2280,2281,2282,2283 --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/model_tracking.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/close_evaluation
python -c "import json;from pathlib import Path;rows=json.loads(Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/close_evaluation/results.json').read_text());valid=[r for r in rows if r['valid_diagnostic']];passed=len(valid)==4 and sum(r['meat_gain']>0 for r in valid)>=2;Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_HUNT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
 exit 0
fi
echo EVALUATING_NORMAL_SPAWN > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
python scripts/eval_hunting_full.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/training/model_tracking.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/evaluation --seeds 1012,1013,1014,1410,1411,1412 --action-repeat 1 --horizon 24000 --workers 1 --record
echo COMPLETE > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_temporal_05/status.txt
