"""Find exact pixel-identical inputs with conflicting ray labels, no model fitting."""
import hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
out=ROOT/'diagnostics/crosshair_alignment_20261210/duplicates';out.mkdir(exist_ok=False)
groups={k:defaultdict(list) for k in ('full_frame','center32')};all_rows=[];frames=[]
for cohort in ('wood_crosshair_data_20261210','wood_crosshair_guided_20261210'):
    source=ROOT/'diagnostics'/cohort
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or not (folder/'student.npz').exists():continue
        rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
        with np.load(folder/'student.npz') as d:pov=d['pov'].copy()
        for i,r in enumerate(rows):
            ray=r['provenance']['ray'];target=int(bool(ray and ray['hit']=='block' and ray['type']=='log' and ray['distance']<=4))
            entry=dict(seed=int(folder.name),row=i,tick=r['tick_before'],ray=ray,target=target,
                state=r['state_before'],last_macro=rows[i-1]['executed_macro'] if i else None)
            ix=len(all_rows);all_rows.append(entry);frames.append(pov[i])
            for kind,im in [('full_frame',pov[i]),('center32',pov[i,16:48,16:48])]:
                groups[kind][hashlib.sha256(im.tobytes()).hexdigest()].append(ix)
report=dict(samples=len(all_rows))
for kind,table in groups.items():
    conflicts=[ids for ids in table.values() if len({all_rows[i]['target'] for i in ids})>1]
    report[kind]=dict(unique_inputs=len(table),conflicting_groups=len(conflicts),
        affected_samples=sum(len(x) for x in conflicts),groups=[[all_rows[i] for i in ids] for ids in conflicts])
    ids=[i for group in conflicts[:8] for i in (next(i for i in group if all_rows[i]['target']==0),next(i for i in group if all_rows[i]['target']==1))]
    if ids:
        canvas=Image.new('RGB',(4*256,((len(ids)+3)//4)*294),'white');draw=ImageDraw.Draw(canvas)
        for j,i in enumerate(ids):
            x,y=j%4*256,j//4*294;im=Image.fromarray(frames[i]).resize((256,256),Image.Resampling.NEAREST)
            d=ImageDraw.Draw(im);d.rectangle((124,124,132,132),outline='red');canvas.paste(im,(x,y))
            r=all_rows[i];ray=r['ray'] or {}
            draw.text((x+2,y+257),'%d row%d y%d'%(r['seed'],r['row'],r['target']),fill='black')
            draw.text((x+2,y+270),'%s %.2f'%(ray.get('type'),ray.get('distance',-1)),fill='black')
            draw.text((x+2,y+282),'previous='+str(r['last_macro']),fill='black')
        canvas.save(out/(kind+'_conflicts.jpg'))
(out/'report.json').write_text(json.dumps(report,indent=2))
print('DUPLICATE_AUDIT',json.dumps({k:v if k=='samples' else {a:b for a,b in v.items() if a!='groups'} for k,v in report.items()}),flush=True)
