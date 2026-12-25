"""Round 07. Reuse the exact natural-spawn rollout loop and frozen weights."""
import sys
import json
import shutil
import subprocess
import course_active as field
from chase_hunt import ChaseHunter

OUT = field.BASE/'course_hunt_07'

def config():
    cfg = field.config()
    for name in ('chase_hunt.py','course_chase.py'):
        cfg['hashes'][name] = field.digest(field.HERE/name)
    return cfg

def main():
    cfg = config()
    path = OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(path.read_text())==cfg
        field.ActiveHunter = ChaseHunter
        field.OUT = OUT
        field.run(int(sys.argv[-1]))
        return
    field.guard()
    OUT.mkdir(exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text())==cfg
    else:
        path.write_text(json.dumps(cfg,indent=2))
    for seed in cfg['seeds']:
        if (OUT/str(seed)/'result.json').exists():
            continue
        field.guard()
        assert config()==cfg
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        field.guard()
        print('CLOSED',seed,flush=True)

if __name__=='__main__':
    main()
