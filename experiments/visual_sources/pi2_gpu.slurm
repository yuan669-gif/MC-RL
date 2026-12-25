#!/bin/bash
#SBATCH --job-name=mc-close
#SBATCH --partition=dgx2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --output=mc-close-%j.log
#SBATCH --error=mc-close-%j.log
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && "${SLURM_JOB_PARTITION:-}" == dgx2 ]] || exit 2
[[ "$(hostname -s)" != *login* ]] || exit 2
cd "$SLURM_SUBMIT_DIR"
test -s yolo_close/data.yaml
test -s yolo_close/val.txt
export OMP_NUM_THREADS=2
export YOLO_OFFLINE=true
export PYTHONUNBUFFERED=1
: "${MC_PYTHON:?set MC_PYTHON to the absolute path of a prepared GPU environment python}"
srun --ntasks=1 "$MC_PYTHON" - <<'PY'
import torch
from pathlib import Path
import yaml
from ultralytics import YOLO
assert torch.cuda.is_available()
print(torch.__version__,torch.cuda.get_device_name(0),flush=True)
print(torch.ones(1,device="cuda").sum().item())
data=Path('yolo_close/data.yaml').resolve()
config=yaml.safe_load(data.read_text())
config['path']=str(data.parent)
import os
target=data.parent/('job-'+os.environ['SLURM_JOB_ID']+'.yaml')
target.write_text(yaml.safe_dump(config))
# From architecture YAML to avoid downloading or loading unverified third-party checkpoints.
model=YOLO('yolo11n.yaml')
model.train(data=str(target),epochs=60,patience=12,imgsz=160,batch=64,workers=4,device=0,
            pretrained=False,amp=False,seed=58420,cache=False,plots=False,
            mosaic=0.15,hsv_h=0.01,hsv_s=0.2,hsv_v=0.2,
            project='runs',name='close-'+os.environ['SLURM_JOB_ID'])
PY
