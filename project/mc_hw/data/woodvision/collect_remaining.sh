#!/usr/bin/env bash
set -e
cd /mnt/d/2027-1/AI/Assignment2/project/mc_hw
source /home/nxz/mc_hw/activate_mc.sh
for s in 51002 51003 51004 51005 51006 51007 51008 51009 51010 51011 51012 51013; do
  if [ "$s" -le 51008 ]; then split=train
  elif [ "$s" -le 51010 ]; then split=cal
  else split=test
  fi
  echo "===SEED $s $split==="
  xvfb-run -a python -u -m woodvision.collect --seed "$s" --split "$split" --ticks 480 --out data/woodvision/v1
  xvfb-run -a python -u -m woodvision.collect --seed "$s" --split "$split" --ticks 240 --episode 1 --policy negative --out data/woodvision/v1
done
