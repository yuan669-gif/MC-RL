#!/usr/bin/env bash
set -eo pipefail
cd /mnt/d/2027-1/AI/Assignment2
source /home/nxz/mc_hw/activate_mc.sh

python -u train_wood_level_bc.py --epochs 8 --out experiments/wood_level_bc_20261211 \
    2>&1 | tee logs/wood-level-bc-20261211.log
