from fix04 import Hunter,NewVision
from validate_hunt04 import OUT,guard,obs
from PIL import Image,ImageDraw
import numpy as np,json
guard()
v=NewVision()
p=OUT/'course_bark'
cards=[]
for seed in (23,83,149,607):
    path=p/str(seed)
    rows=list(map(json.loads,(path/'trace.jsonl').read_text().splitlines()))
    frames=np.load(path/'frames.npz')['frames']
    seen=[]
    for im,r in zip(frames,rows):
        q,m=Hunter(v).choose(dict(obs(im),location_stats=dict(pitch=r['pitch'])),0)
        if q.get('target') or r.get('target'):
            d=q.get('target') or r['target']
            seen.append((r['tick'],d['score'],im,d['box'],q['action']=='attempt'))
    print(seed,len(seen),sum(x[-1] for x in seen))
    for t,score,im,box,attack in sorted(seen,key=lambda x:(x[-1],x[1]),reverse=True)[:12]:
        card=Image.fromarray(im)
        draw=ImageDraw.Draw(card)
        draw.rectangle(box,outline='cyan')
        draw.text((1,1),f'{seed} {t} {"A" if attack else ""}',fill='yellow')
        cards.append(card)
    while len(cards)%12:cards.append(Image.new('RGB',(128,128)))
sheet=Image.new('RGB',(768,128*((len(cards)+5)//6)))
for j,card in enumerate(cards):sheet.paste(card,(j%6*128,j//6*128))
sheet.save(p/'missed.png')
