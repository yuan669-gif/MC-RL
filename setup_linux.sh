#!/usr/bin/env bash
# Run inside Ubuntu after WSL installation. Does not start training.
set -euo pipefail
SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'Requires Linux x86_64 (Ubuntu WSL2).'; exit 1
fi
if [[ "$HOME" != /home/nxz ]]; then
  echo 'This handoff contains /home/nxz paths, including checkpoint metadata.'
  echo 'Use the nxz Ubuntu account or migrate paths before running this script.'; exit 1
fi
sudo apt-get update
sudo apt-get install -y build-essential git curl wget libxml2-dev libxslt1-dev gfortran libopenblas-dev xvfb xauth x11-xserver-utils libgl1 libglu1-mesa unzip
if ! command -v conda >/dev/null 2>&1; then
  if [[ ! -x "$HOME/miniconda3/bin/conda" ]]; then
    installer="$(mktemp --suffix=.sh)"
    curl --fail --location https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh --output "$installer"
    bash "$installer" -b -p "$HOME/miniconda3"
    rm -- "$installer"
  fi
  export PATH="$HOME/miniconda3/bin:$PATH"
fi
MC_PREFIX="$HOME/.local/share/mamba/envs/mc"
if [[ ! -x "$MC_PREFIX/bin/python" ]]; then
  conda create -y -p "$MC_PREFIX" --override-channels -c conda-forge python=3.8 openjdk=8 pip=24.0 setuptools=65.5.0 wheel=0.38.4
fi
export JAVA_HOME="$MC_PREFIX"
export PATH="$MC_PREFIX/bin:$PATH"
# Never overwrite an existing Linux project with the handoff snapshot.
for name in mc_hw AI_homework; do
  if [[ ! -e "$HOME/$name" ]]; then cp -a "$SOURCE/project/$name" "$HOME/$name"; fi
done
cd "$HOME/mc_hw"
echo '23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d  minerl-0.4.4-cp38-cp38-linux_x86_64.whl' | sha256sum -c -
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
echo 'Dependencies and offline tests completed. Real Minecraft reset remains a separate check.'
