#!/bin/bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/runtime:/home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/runtime/scripts
export OMP_NUM_THREADS=1
cd /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/runtime
trap 'echo FAILED > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/status.txt' ERR
echo TESTING_ATTACK_OBSERVER > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/status.txt
python -m unittest discover -s tests -p test_hit_audit.py -v > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/tests.log 2>&1
echo AUDITING_NATURAL_HITS > /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/status.txt
python scripts/audit_natural_hits.py --checkpoint /home/nxz/mc_hw/experiments/food_tools/runs/hunting_navigation_02/weights/navigation.pt --base /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/runtime/frozen/bc_wood_safety/skills.pt --out /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01/evaluation --seeds 3900,4001,4101
python scripts/hit_audit_finish.py /home/nxz/mc_hw/experiments/food_tools/runs/hunting_hit_audit_01
