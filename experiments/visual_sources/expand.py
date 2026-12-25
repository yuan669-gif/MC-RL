"""Serial download recovery, annotation conversion and train exports. Never runs model training."""
import json
import psutil
import time
import subprocess
import sys
from datetime import datetime
from download import ROOT,fetch
from consolidate import build
from ray_labels import run

MOBS=(2,4,7,13,19,26,31)
RAYS=(0,5,10,15,1,3,7,9,11,13,17,2,4,6,8,12,14,16)


def note(msg):
    print(datetime.now().isoformat(timespec='seconds'),msg,flush=True)


def prepare_animals():
    for script in ['prepare','finalize']:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/(script+'.py'))],check=True)


def main():
    pending=[]
    for pid in sys.argv[1:]:
        try:
            job=psutil.Process(int(pid))
            if any(s.replace(chr(92),'/').endswith(('visual_sources/download.py','visual_sources/coco_prey.py'))
                   for s in job.cmdline()):
                pending.append(job)
        except psutil.NoSuchProcess:
            continue
    note('waiting for existing downloads '+str([p.pid for p in pending]))
    while pending:
        for i in RAYS[:4]:
            path=ROOT/f'captures-{i:03d}.parquet'
            if path.exists() and not (ROOT/'ray'/path.stem/'summary.json').exists():
                note('converting verified '+path.name)
                run(i)
                build()
        time.sleep(60)
        pending=[p for p in pending if p.is_running()]
    note('staging verified files')
    failures=[]
    for i in MOBS:
        path=ROOT/f'train-{i:05d}-of-00035.parquet'
        if not path.exists():
            fetch([i])
        if not path.exists():
            failures.append(path.name)
    prepare_animals()
    for i in RAYS:
        path=ROOT/f'captures-{i:03d}.parquet'
        if not path.exists():
            fetch([i],True)
        if not path.exists():
            failures.append(path.name)
            continue
        if not (ROOT/'ray'/path.stem/'summary.json').exists():
            note('converting '+path.name)
            run(i)
        build()
    meta=ROOT/'twoturtles_prey/manifest.json'
    if not meta.exists() or len(json.loads(meta.read_text()))<188:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'coco_prey.py')],check=True)
    note(dict(failed_shards=failures,coco_images=len(json.loads(meta.read_text()))))
    subprocess.run([sys.executable,'-B',str(ROOT/'export_yolo.py')],check=True)
    note('done')


if __name__=='__main__':main()
