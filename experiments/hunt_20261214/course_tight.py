"""Four diagnostic seeds only. Not part of the ten-map score."""
import sys
import json
import shutil
import subprocess
from tight_hunt import make_tight_hunter, AREA_MULTIPLIER
import course_chase as chase

field=chase.field
OUT=field.BASE/'course_hunt_tight'

def main():
    cfg=chase.config()
    cfg['area_multiplier']=AREA_MULTIPLIER
    cfg['seeds']=[11,211,307,607]
    for name in ('feedback_hunt.py','close_hunt.py','tight_hunt.py','course_tight.py'):
        cfg['hashes'][name]=field.digest(field.HERE/name)
    path=OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(path.read_text())==cfg
        field.OUT=OUT
        field.ActiveHunter=make_tight_hunter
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
