"""Build a self-contained private PAI training archive from the fixed Pi batch."""
import hashlib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
src = root.parent / "pi2_batch01"
data = ("wood03_train", "wood03_val", "wood03_init", "hunt06_train",
        "hunt06_val", "hunt06_init", "close01_train", "close01_val")
code = (src / "train_serial.py").read_text(encoding="utf-8")
gate = "os.environ.get('SLURM_JOB_PARTITION')=='dgx2'"
assert code.count(gate) == 1
code = code.replace(gate, "torch.cuda.get_device_name(0).split()[-1]=='A10'")
hook = "        save(directory/'last.pt',ck)"
assert code.count(hook) == 1
code = code.replace(hook, hook + """
        if e == 1 or e % 5 == 0 or e == epochs:
            import shutil
            out = Path(os.environ['MC_OUTPUT'])
            for filename in ('best.pt','last.pt','metrics.jsonl'):
                shutil.copyfile(directory/filename, out/(name+'-'+filename))
            print('SAVED', name, e, flush=True)""")
compile(code, "train_serial.py", "exec")
archive = root / "mc_a10.zip"
with zipfile.ZipFile(archive, "w") as z:
    for file in ["data.json", "trunk.py", "tiny_yolo.py", "yolo02_model.py"] + [x+".npz" for x in data]:
        z.write(src/file, file)
    z.writestr("train_serial.py", code)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
script = """set -eu
export PYTHONUNBUFFERED=1
export MC_OUTPUT=/mnt/data/run01
mkdir -p "$MC_OUTPUT"
work=$(mktemp -d /tmp/mc.XXXXXXXX)
cd "$work"
cp /mnt/data/mc_a10.zip .
echo 'SHA256  mc_a10.zip' | sha256sum -c -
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
""".replace("SHA256", sha)
(root/"start.sh").write_bytes(script.encode())
print(archive.stat().st_size, sha)
