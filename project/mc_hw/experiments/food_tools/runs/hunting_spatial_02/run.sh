#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/runtime
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt' ERR
echo TESTING_PURSUIT_CONTROLLER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt
python -m compileall -q mc_rl/hunt_pursuit.py mc_rl/hunt_spatial.py mc_rl/macros.py scripts/eval_hunt_spatial.py
python -m unittest discover -s tests -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/tests.log 2>&1
python -c "import torch;from pathlib import Path;data=torch.load('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_01/training/model.pt',map_location='cpu');data['controller_version']=2;Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/controller').mkdir(exist_ok=True);torch.save(data,'/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/controller/model.pt')"
echo EVALUATING_CONTROLLER_V2 > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt
python scripts/eval_hunt_spatial.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/controller/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/close_evaluation --seeds 2280,2281,2282,2283
echo EVALUATING_CONTROLLER_V2_FRESH > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt
python scripts/eval_hunt_spatial.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/controller/model.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/fresh_evaluation --seeds 2880,2881,2882,2883
python -c "import json;from pathlib import Path;r=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02');rows=json.loads((r/'close_evaluation/results.json').read_text())+json.loads((r/'fresh_evaluation/results.json').read_text());passed=sum(x['meat_gain']>0 for x in rows)>=4 and sum(x['out_of_reach_attacks'] for x in rows)<=max(1,.25*sum(x['attacks'] for x in rows));(r/'diagnostic_gate.txt').write_text('PASS' if passed else 'FAIL')"
if [ "$(cat /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/diagnostic_gate.txt)" != PASS ]; then
 echo COMPLETE_NEEDS_PURSUIT_IMPROVEMENT > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt
 exit 0
fi
echo COMPLETE_CONTROLLER_DIAGNOSTIC_PASSED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_spatial_02/status.txt
