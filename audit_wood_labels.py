"""Stratified visual review of existing corrections, without invented ray metadata."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
sys.path.insert(0,'/home/nxz/mc_upstream')
sys.path.insert(0,str(ROOT/'experiments/wood_feedback_20261210/code'))
from final_bc_wood.macros import MACROS
source=ROOT/'experiments/wood_feedback_20261210/corrections'
out=ROOT/'diagnostics/wood_label_audit_20261210';out.mkdir(exist_ok=False)
report={'limitations':'Saved corrections contain no expert target/ray/actual executed action; visual inspection cannot certify hidden target or reach. No labels are filtered using unavailable metadata.','episodes':[]}
for path in sorted(source.glob('wood_*.npz')):
    with np.load(path) as f:d={k:f[k] for k in f.files}
    y=d['labels'];ticks=np.rint(d['vec'][:,11]*24000).astype(int)
    row=dict(file=path.name,samples=len(y),labels={MACROS[int(c)]:int((y==c).sum()) for c in np.unique(y)},
             nonmonotonic_ticks=int((np.diff(ticks)<0).sum()),large_gaps_over_192=int((np.diff(ticks)>192).sum()))
    report['episodes'].append(row)
    ids=[]
    for c in np.unique(y):
        if MACROS[int(c)].startswith(('turn_','look_')) or MACROS[int(c)]=='chop':
            candidates=np.where(y==c)[0];ids.extend(candidates[np.linspace(0,len(candidates)-1,min(4,len(candidates)),dtype=int)])
    sheet=Image.new('RGB',(6*192,((len(ids)+5)//6)*220),'white');draw=ImageDraw.Draw(sheet)
    for j,i in enumerate(ids):
        x,z=j%6*192,j//6*220
        sheet.paste(Image.fromarray(d['pov'][i]).resize((192,192)),(x,z))
        draw.text((x+2,z+193),'row=%d t=%d %s'%(i,ticks[i],MACROS[y[i]]),fill='black')
        draw.text((x+2,z+206),'pitch=%g'%(d['vec'][i,8]*90),fill='black')
    sheet.save(out/(path.stem+'.jpg'))
    print('LABEL_AUDIT',json.dumps(row),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2))
