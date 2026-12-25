from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

run=Path('/home/nxz/mc_hw/experiments/food_tools/runs/hunting_close_factor_03')
out=Path('/mnt/d/2027-1/AI/Assignment2/diagnostics/hunting03')
p=dict(np.load(out/'validation_predictions.npz'))
offset=0;chosen=[]
for f in sorted((run/'validation').glob('world_*.npz')):
 with np.load(f) as e:
  n=len(e['pov'])-3;s=slice(offset,offset+n)
  ready=(p['alignment'][s,1]>=.8)&(p['attack'][s,1]>=.9)&(p['range'][s,2]<.5)
  t=e['attackable'][3:]==1
  for name,mask in [('FP',ready&~t),('FN',~ready&t)]:
   ids=np.flatnonzero(mask)
   if len(ids):
    j=int(ids[len(ids)//2])+3
    chosen.append((e['pov'][j].copy(),f'{f.stem} {name} frame {j}',f'd={e["distance"][j]:.2f} a={e["alignment"][j]} hit={e["attackable"][j]}'))
  offset+=n
canvas=Image.new('RGB',(4*260,4*310),'white');draw=ImageDraw.Draw(canvas)
for i,(frame,title,label) in enumerate(chosen):
 x=(i%4)*260;y=(i//4)*310
 canvas.paste(Image.fromarray(frame).resize((256,256),Image.Resampling.NEAREST),(x,y))
 draw.text((x+3,y+260),title,fill='black');draw.text((x+3,y+278),label,fill='black')
canvas.save(out/'validation_errors.png')
counts={key:[0,0] for key in ['alignment','attackable','range_known']}
for f in sorted((run/'train').glob('world_*.npz')):
 with np.load(f) as e:
  for key in counts:
   v=e[key][3:].astype(bool);counts[key][0]+=int((~v).sum());counts[key][1]+=int(v.sum())
(out/'training_label_counts.json').write_text(json.dumps(counts,indent=2));print(counts)
