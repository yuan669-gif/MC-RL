set -e
cd /mnt/d/2027-1/AI/Assignment2
source /home/nxz/mc_hw/activate_mc.sh
python -B -c 'from run_wood_navigation import guard; guard()'
exec python -B -u experiments/hunt_20261214/mine_bc01.py
