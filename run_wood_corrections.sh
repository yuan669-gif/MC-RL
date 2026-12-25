#!/usr/bin/env bash
set -euo pipefail
cd /home/nxz/mc_hw
source activate_mc.sh
root=/mnt/d/2027-1/AI/Assignment2
exp="$root/experiments/wood_feedback_20261210"
echo 'WOOD_PIPELINE_WAITING_FOR_SCHEMA_SHORT_TEST'
# Avoid running a second Minecraft instance. Stop on failure or timeout.
for attempt in $(seq 1 120); do
    if [ -f "$root/diagnostics/wood_schema_fix_20261210/complete.json" ]; then break; fi
    if find "$root/diagnostics/wood_schema_fix_20261210" -name failure.json -print -quit | grep -q .; then
        echo 'PRIOR_SHORT_TEST_FAILED'; exit 1
    fi
    sleep 15
done
test -f "$root/diagnostics/wood_schema_fix_20261210/complete.json"
echo 'WOOD_PIPELINE_COLLECTING_CORRECTIONS'
xvfb-run -a python "$root/collect_wood_corrections.py"
echo 'WOOD_PIPELINE_TRAINING_BC'
python "$root/train_wood_balanced.py" --data-dir "$exp/corrections/merged" --out "$exp/training_corrected"
echo 'WOOD_PIPELINE_COMPLETE_NO_SUBMISSION_PROMOTION'
