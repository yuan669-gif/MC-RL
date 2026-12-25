#!/bin/bash
set -e
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH=/home/nxz/mc_hw/experiments/food_tools:/home/nxz/mc_hw/experiments/food_tools/scripts
cd /home/nxz/mc_hw/experiments/food_tools
python scripts/collect_render_grounding.py --out runs/hunting_render_curriculum_01/pilot_clutter --stage clutter --seeds 6111 --poses 4
python scripts/collect_render_grounding.py --out runs/hunting_render_curriculum_01/pilot_slope --stage slope --seeds 6112 --poses 4
python scripts/collect_render_grounding.py --out runs/hunting_render_curriculum_01/pilot_natural --stage natural --seeds 6113 --poses 4
