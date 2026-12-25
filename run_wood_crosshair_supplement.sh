#!/usr/bin/env bash
set -euo pipefail
cd /home/nxz/mc_hw
source activate_mc.sh
root=/mnt/d/2027-1/AI/Assignment2
data="$root/diagnostics/wood_crosshair_guided_20261210"
echo WOOD_CROSSHAIR_SUPPLEMENT_COLLECTING
xvfb-run -a python "$root/collect_wood_audited.py" --out "$data" --seeds 33420 33421 33422 33423 33424 33425 33426 33427 --ticks 2000 --expert-fraction .85 --stop-logs 6
python "$root/analyze_wood_provenance.py" --out "$data"
echo WOOD_CROSSHAIR_SUPPLEMENT_TRAINING
python "$root/train_wood_crosshair.py" --source "$root/diagnostics/wood_crosshair_data_20261210" --extra-source "$data" --out "$root/experiments/wood_crosshair_20261210/training_supplemented"
echo WOOD_CROSSHAIR_SUPPLEMENT_COMPLETE
