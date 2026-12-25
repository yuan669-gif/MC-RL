#!/bin/bash
#SBATCH --job-name=mc-vis01
#SBATCH --partition=dgx2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=training-%j.log
#SBATCH --error=training-%j.log
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && "${SLURM_JOB_PARTITION:-}" == dgx2 && "$(hostname -s)" != *login* ]] || exit 2
cd "$SLURM_SUBMIT_DIR"
echo "RUNNING job=$SLURM_JOB_ID node=$(hostname) $(date)"
sha256sum --check files.sha256
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
IMG=/lustre/share/singularity/modules/pytorch/1.6.0.sif
test -r "$IMG"
test ! -e results
srun --ntasks=1 /usr/bin/singularity exec --nv --bind "$PWD:/workspace/mcvis" --pwd /workspace/mcvis "$IMG" python -u -B train_serial.py --check
srun --ntasks=1 /usr/bin/singularity exec --nv --bind "$PWD:/workspace/mcvis" --pwd /workspace/mcvis "$IMG" python -u -B train_serial.py
echo TRAINING_EXIT=0
