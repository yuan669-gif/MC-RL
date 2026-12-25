#!/usr/bin/env bash
# One-command pipeline. Run from WSL: bash ~/mc_hw/run_all.sh
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./activate_mc.sh

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
Usage: bash run_all.sh [output-directory]
Defaults: runs/full_run, ENV_KIND=minerl, NUM_ENVS=1, DEMO_STEPS=10000,
BC_EPOCHS=20, TOTAL_TICKS=2000000, DEVICE=cpu, EVAL_WORKERS=1.
Override defaults via environment variables. Completed stages are skipped.
Keep the same settings when restarting an existing output directory.
Incomplete stages are archived and restarted from the beginning.
Ctrl+C stops the pipeline; run the same command to restart it.
HELP
  exit 0
fi
[[ $# -le 1 ]] || { echo 'Expected at most one output directory'; exit 2; }
ENV_KIND=${ENV_KIND:-minerl}
NUM_ENVS=${NUM_ENVS:-1}
DEMO_STEPS=${DEMO_STEPS:-10000}
BC_EPOCHS=${BC_EPOCHS:-20}
TOTAL_TICKS=${TOTAL_TICKS:-2000000}
DEVICE=${DEVICE:-cpu}
EVAL_WORKERS=${EVAL_WORKERS:-1}
[[ $ENV_KIND == minerl || $ENV_KIND == mock ]] || { echo 'Invalid ENV_KIND'; exit 2; }
for value in "$NUM_ENVS" "$DEMO_STEPS" "$BC_EPOCHS" "$TOTAL_TICKS" "$EVAL_WORKERS"; do
  [[ $value =~ ^[1-9][0-9]*$ ]] || { echo 'Budgets and worker counts must be positive integers'; exit 2; }
done
mkdir -p -- "${1:-runs/full_run}"
OUT=$(realpath -- "${1:-runs/full_run}")
exec 9>"$OUT/.lock"
flock -n 9 || { echo "Another pipeline is using $OUT"; exit 1; }
CONFIG=$(printf '%s\n' "ENV_KIND=$ENV_KIND" "NUM_ENVS=$NUM_ENVS" "DEMO_STEPS=$DEMO_STEPS" "BC_EPOCHS=$BC_EPOCHS" "TOTAL_TICKS=$TOTAL_TICKS" "DEVICE=$DEVICE" "EVAL_WORKERS=$EVAL_WORKERS")
if [[ -f $OUT/settings.txt ]]; then
  [[ $(cat "$OUT/settings.txt") == "$CONFIG" ]] || { echo 'Settings differ. Use a new output directory or restore the original settings.'; exit 1; }
else
  printf '%s\n' "$CONFIG" > "$OUT/settings.txt"
fi
trap 'echo "Pipeline interrupted. Completed stages remain saved in $OUT. Rerun the same command to restart incomplete stages."; exit 130' INT TERM
trap 'echo "Pipeline failed at line $LINENO. See stage console.log under $OUT."' ERR
stage() {
  local name=$1
  shift
  if [[ -f $OUT/$name/.done ]]; then
    echo "SKIP completed stage: $name"
    return
  fi
  if [[ -e $OUT/$name ]]; then
    local archive
    archive=$(mktemp -d "$OUT/${name}_interrupted_XXXXXXXX")
    mv -- "$OUT/$name" "$archive/previous"
    echo "Preserved incomplete stage: $archive/previous"
  fi
  mkdir -p -- "$OUT/$name"
  echo "START $name $(date -Is)"
  "$@" 2>&1 | tee "$OUT/$name/console.log"
  touch "$OUT/$name/.done"
  echo "DONE $name $(date -Is)"
}
echo "Pipeline output: $OUT"
stage demo python -u scripts/mcrl.py demo --env "$ENV_KIND" --num-envs "$NUM_ENVS" --steps "$DEMO_STEPS" --run "$OUT/demo"
stage bc python -u scripts/mcrl.py bc --device "$DEVICE" --demos "$OUT/demo/demo_0.npz" --epochs "$BC_EPOCHS" --run "$OUT/bc"
stage ppo python -u scripts/mcrl.py ppo --env "$ENV_KIND" --device "$DEVICE" --num-envs "$NUM_ENVS" --init "$OUT/bc/bc.pt" --total-ticks "$TOTAL_TICKS" --run "$OUT/ppo"
# Always evaluate the final model for a reproducible selection rule.
stage eval python -u scripts/mcrl.py eval --env "$ENV_KIND" --device "$DEVICE" --agent policy --checkpoint "$OUT/ppo/last.pt" --workers "$EVAL_WORKERS" --record --run "$OUT/eval"
# Render is safe to rerun if interrupted.
python scripts/mcrl.py render --run "$OUT/eval" 2>&1 | tee "$OUT/render.log"
echo "Completed. Report: $OUT/eval/eval_policy.json"
echo "Training dashboard: $OUT/ppo/dashboard.html"
