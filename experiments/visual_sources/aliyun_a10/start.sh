set -eu
export PYTHONUNBUFFERED=1
export MC_OUTPUT=/mnt/data/run01
mkdir -p "$MC_OUTPUT"
work=$(mktemp -d /tmp/mc.XXXXXXXX)
cd "$work"
cp /mnt/data/mc_a10.zip .
echo 'e170565a93da3779d8968f7d1990cd98fb6944f496f949bc5aa1715ec06bb19d  mc_a10.zip' | sha256sum -c -
python -m zipfile -e mc_a10.zip .
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
status=0
touch train.log
timeout -k 15s 2280s python -u train_serial.py > train.log 2>&1 &
pid=$!
tail -n +1 -f --pid="$pid" train.log &
viewer=$!
wait "$pid" || status=$?
wait "$viewer" || true
cp train.log "$MC_OUTPUT/train.log"
if [ -d results ]; then
    python -m zipfile -c weights.zip results train.log data.json
    cp weights.zip "$MC_OUTPUT/weights.zip"
fi
exit "$status"
