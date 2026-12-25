#!/usr/bin/env bash
set -euo pipefail
export JAVA_HOME=/home/nxz/.local/share/mamba/envs/mc
export PATH="$JAVA_HOME/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1
cd /home/nxz/mc_hw
python -m pip install 'numpy==1.24.4' 'opencv-python==4.10.0.84' 'gym==0.17.3'
python -m pip install 'torch==2.4.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install ./minerl-0.4.4-cp38-cp38-linux_x86_64.whl
python -m pip install -r requirements.txt
python scripts/install_compat.py
python --version
java -version
python -m pip check
python -m unittest discover -s tests -v
cd experiments/food_tools
python -m unittest discover -s tests -p test_close_factor.py -v
python -m unittest discover -s tests -p 'test_*sampling.py' -v
python /mnt/d/2027-1/AI/Assignment2/verify_submission.py \
  --upstream /home/nxz/mc_upstream \
  --submission /home/nxz/AI_homework/524030910030/524030910030
python -m pip freeze > /mnt/d/2027-1/AI/Assignment2/environment-installed.txt
