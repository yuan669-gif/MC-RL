"""Inspect conflicting detections at the moment a pursuit or scan broke off."""
import json
from PIL import Image,ImageDraw
import numpy as np
from active_hunt import guard,Vision,BASE
src=BASE/'course_hunt_06'
guard()
vision=Vision()
sheet=Image.new('RGB',(6*132,4*148),'#111622')
index=0
for seed,ticks in [(211,[40,56,60,136,148,152,156,164]),(307,[420,424]),(401,[620,624]),(607,[96,100,104,108,112,116]),(83,[704,708]),(23,[800,804]),(503,[732,780])]:
    rows=[json.loads(s) for s in (src/str(seed)/'trace.jsonl').read_text().splitlines()]
    frames=np.load(src/str(seed)/'frames.npz')['frames']
    for t in ticks:
        a=rows[t//4]
        im=frames[t//4]
        pic=Image.fromarray(im)
        draw=ImageDraw.Draw(pic)
        info=[]
        for d in vision(im):
            wolf=d['wolf']>=.5 or d['crop_wolf']>.92 and d['wolf']>.12
            if not wolf and d['score']<.47:continue
            draw.rectangle(d['box'],outline='#ff9900' if wolf else 'cyan')
            info.append('%s(%d,%d) %.2f %.2f %.2f'%('W' if wolf else d['kind'],d['cx'],d['cy'],d['obj'],d['wolf'],d['crop_wolf']))
        x,y=index%6*132,index//6*148
        sheet.paste(pic,(x,y+18))
        ImageDraw.Draw(sheet).text((x,y),f"{seed} {t} {a['action']}",fill='white')
        print(seed,t,a['action'],' '.join(info[:4]))
        index+=1
sheet.save(src/'interrupts.png')
