"""Two diagnostic seeds only. Not part of the ten-map score."""
import sys
import json
import shutil
import subprocess
from feedback_hunt import make_feedback_hunter
import course_chase as chase

field=chase.field
OUT=field.BASE/'course_hunt_memory'

def main():
    cfg=chase.config()
    cfg['seeds']=[307,211]
    for name in ('feedback_hunt.py','course_memory.py'):
        cfg['hashes'][name]=field.digest(field.HERE/name)
    path=OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(path.read_text())==cfg
        field.OUT=OUT
        field.ActiveHunter=make_feedback_hunter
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
        print('START',seed,round(shutil.disk_usage('/mnt/c').free/2**30,2),flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-u',__file__,'--worker',str(seed)],check=True)
        field.guard()
        print('CLOSED',seed,flush=True)

if __name__=='__main__':
    main()
