#!/bin/bash
set -euo pipefail
RUN=/home/nxz/mc_hw/experiments/food_tools/runs/hunting_render_curriculum_01
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$RUN/runtime:$RUN/runtime/scripts"
export OMP_NUM_THREADS=1
cd "$RUN/runtime"
trap 'echo FAILED > "$RUN/status.txt"' ERR
echo TESTING_RENDER_GROUNDING > "$RUN/status.txt"
python -m unittest discover -s tests -p test_render_grounding.py -v > "$RUN/tests.log" 2>&1
stages=(flat clutter slope natural)
for index in 0 1 2 3; do
 stage=${stages[$index]}
 base=$((6200+100*index))
 for split in train validation test; do
  if [ "$split" = train ]; then seeds="$base,$((base+1)),$((base+2)),$((base+3)),$((base+4)),$((base+5))"; fi
  if [ "$split" = validation ]; then seeds="$((base+30)),$((base+31))"; fi
  if [ "$split" = test ]; then seeds="$((base+60)),$((base+61))"; fi
  echo "COLLECTING_${stage^^}_${split^^}" > "$RUN/status.txt"
  python scripts/collect_render_grounding.py --out "$RUN/data/$stage/$split" --stage "$stage" --seeds "$seeds" --poses 40
 done
 echo "TRAINING_${stage^^}_GROUNDING" > "$RUN/status.txt"
 if [ ! -f "$RUN/training/$stage/result.json" ]; then
  python scripts/train_render_grounding.py --run "$RUN" --stage "$stage" --epochs 25
 fi
done
python scripts/train_render_grounding.py --run "$RUN" --finish
