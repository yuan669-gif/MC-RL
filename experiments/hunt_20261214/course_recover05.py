"""Frozen YOLO05, ten natural course maps."""
import sys
import json
import shutil
import subprocess
from recover05 import RecoverHunter
from validate_hunt04 import NewVision
import torch
from pathlib import Path
import course_chase as chase

field=chase.field
OUT=field.BASE/'hunt05/recover'
BEST=OUT.parent/'best.pt'
SHA='59394ee261a663af679c0cc7566eb0f92c562bbc383ca1397945ea8c255d7a8d'

def Hunter():
    v=NewVision()
    ck=torch.load(BEST,map_location='cpu',weights_only=False)
    assert ck['epoch']==1 and field.digest(BEST)==SHA
    v.new.model.load_state_dict(ck['state_dict'])
    v.new.model.eval().requires_grad_(False)
    return RecoverHunter(v)

def main():
    cfg=chase.config()
    cfg['area_multiplier']=1
    cfg['seeds']=list(field.EVAL_SEEDS)
    for name in ('recover05.py','course_recover05.py','course05.py','safe_hunt05.py','native_128/hunt05/best.pt','feedback_hunt.py','close_hunt.py','fix04.py','course_hunt04.py','course_bark04.py','cross04.py','bark04.py','horizon04.py',
                 '../../wood_close_signal.py','../../spatial_wood_model.py','native_128/hunt04/bark_gate.json',
                 'refined03.py','pursuit04.py','validate_hunt04.py','native_128/hunt04/best.pt',
                 'native_128/yolo_03_hunt/20261218_01/src/yolo03_adapter.py',
                 'native_128/yolo_03_hunt/20261218_01/src/water_filter.py'):
        cfg['hashes'][name]=field.digest(field.HERE/name)
    assert cfg['hashes']['native_128/hunt05/best.pt']==SHA
    cfg['detector']='YOLO05 epoch 1'
    gate=json.loads((field.BASE/'hunt04/bark_gate.json').read_text())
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
