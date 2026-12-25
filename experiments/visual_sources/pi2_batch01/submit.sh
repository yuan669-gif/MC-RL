#!/bin/bash
set -eu
if [[ ! -s job.id ]]; then
    test -r /lustre/share/singularity/modules/pytorch/1.6.0.sif
    test -x /usr/bin/singularity
    mkdir submitted
    if ! sbatch --parsable train.slurm > job.id; then
        echo 'Submission failed. Check scheduler message.'
        exit 1
    fi
fi
id=$(cut -d';' -f1 job.id)
[[ "$id" =~ ^[0-9]+$ ]] || exit 1
echo "SLURM_JOB_ID=$id"
echo "REMOTE_LOG=$PWD/training-$id.log"
while [[ ! -e training-$id.log ]]; do
    state=$(squeue -h -j "$id" -o '%T %R' || true)
    if [[ -z "$state" ]]; then
        sleep 5
        if [[ ! -e training-$id.log ]]; then
            echo 'No longer queued. Check sacct.'
            exit 1
        fi
        break
    fi
    echo "$(date +%T) $state"
    sleep 30
done
tail -n +1 -f "training-$id.log" &
stream=$!
trap 'kill "$stream" 2>/dev/null || true' EXIT
while [[ -n "$(squeue -h -j "$id" -o '%T' || true)" ]]; do sleep 45; done
sleep 3
if grep -q '^TRAINING_EXIT=0' "training-$id.log"; then
    echo "ALL_DONE job=$id"
else
    echo "Inspect training-$id.log and sacct -j $id"
    exit 1
fi
