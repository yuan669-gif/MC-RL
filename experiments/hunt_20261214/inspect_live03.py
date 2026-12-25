"""Summarize paired near-range diagnoses and actual closed-loop attempts."""
from pathlib import Path
import csv,json
from PIL import Image,ImageDraw
import numpy as np
OUT=Path(__file__).resolve().parent/'native_128/near03'
pairs=[]
for seed in (9895,9896,9897,9898):
    folder=OUT/'live'/str(seed)
    result=json.loads((folder/'result.json').read_text())
    print(seed,result['ticks'],result['meat'],result['feedback'],result['actions'])
    rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
    frames=np.load(folder/'frames.npz')['frames']
    for i,r in enumerate(rows):
        if r['action']!='attempt':continue
        assert r['motion']['attack'] and r['target']['box_area']>=r['target']['min_area']
        after=next((a for a in rows[i+1:i+3] if a.get('attempt_tick')==r['tick']),None)
        j=after['tick']//4 if after else min(i+1,len(frames)-1)
        label=after['feedback'] if after else 'end'
        pairs.append((f"{result['kind']} t{r['tick']} {r['target']['kind']} {label}",frames[i],frames[j],r['target']['box']))
with (OUT/'9894/comparison.csv').open() as f:
    records=list(csv.DictReader(f))
z=np.load(OUT/'9894/rgb.npz')['im']
for i in sorted({int(r['i']) for r in records if r['k']=='wolf' and r['attack']=='1' and r['scheme']=='F'}):
    pairs.append((f'9894 wolf false swing #{i}',z[i],z[i+1],json.loads((OUT/'9894/cache.json').read_text())[i]['b']))
sheet=Image.new('RGB',(3*260,148*((len(pairs)+2)//3)),'#141920')
for i,(title,im,after,b) in enumerate(pairs):
    x,y=(i%3)*260,(i//3)*148
    pic=Image.fromarray(im)
    ImageDraw.Draw(pic).rectangle(b,outline='cyan')
    sheet.paste(pic,(x,y+18))
    sheet.paste(Image.fromarray(after),(x+130,y+18))
    ImageDraw.Draw(sheet).text((x,y),title,fill='white')
sheet.save(OUT/'attempts.png')
