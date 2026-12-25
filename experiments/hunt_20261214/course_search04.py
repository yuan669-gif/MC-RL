"""Frozen YOLO04, ten natural course maps."""
import sys
import json
import shutil
import subprocess
from search04 import SearchHunter as Hunter
from pathlib import Path
import course_chase as chase

field=chase.field
OUT=field.BASE/'hunt04/course_search'

def main():
    cfg=chase.config()
    cfg['area_multiplier']=1
    cfg['seeds']=list(field.EVAL_SEEDS)
    for name in ('feedback_hunt.py','close_hunt.py','fix04.py','course_hunt04.py','course_bark04.py','search04.py','course_search04.py','cross04.py','bark04.py','horizon04.py',
                 '../../wood_close_signal.py','../../spatial_wood_model.py','native_128/hunt04/bark_gate.json',
                 'refined03.py','pursuit04.py','validate_hunt04.py','native_128/hunt04/best.pt',
                 'native_128/yolo_03_hunt/20261218_01/src/yolo03_adapter.py',
                 'native_128/yolo_03_hunt/20261218_01/src/water_filter.py'):
        cfg['hashes'][name]=field.digest(field.HERE/name)
    gate=json.loads((OUT.parent/'bark_gate.json').read_text())
    assert gate['code']==cfg['hashes']['bark04.py']
    for p,h in gate['weights'].items():
        assert field.digest(Path(p))==h
    path=OUT/'config.json'
    if '--worker' in sys.argv:
        assert json.loads(path.read_text())==cfg
        field.OUT=OUT
        field.ActiveHunter=Hunter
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
