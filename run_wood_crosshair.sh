#!/usr/bin/env bash
set -euo pipefail
cd /home/nxz/mc_hw
source activate_mc.sh
root=/mnt/d/2027-1/AI/Assignment2
data="$root/diagnostics/wood_crosshair_data_20261210"
echo WOOD_CROSSHAIR_COLLECTING
xvfb-run -a python "$root/collect_wood_audited.py" --out "$data" --seeds 33410 33411 33412 33413 33414 33415 33416 33417 --ticks 1200
python "$root/analyze_wood_provenance.py" --out "$data"
echo WOOD_CROSSHAIR_TRAINING
python "$root/train_wood_crosshair.py" --source "$data" --out "$root/experiments/wood_crosshair_20261210/training"
echo WOOD_CROSSHAIR_PIPELINE_COMPLETE
