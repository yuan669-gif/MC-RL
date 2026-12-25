from pathlib import Path
from collections import Counter
import json,numpy as np
from PIL import Image,ImageDraw
root=Path(__file__).parent/'native_128/hunt04/hard_v1'
rows=list(map(json.loads,(root/'scores.jsonl').read_text().splitlines()))
print(Counter(r['seed'] for r in rows))
hard=[r for r in rows if r['seed']>=9940 and r['target']]
print(len(hard),Counter(r['group'] for r in hard),Counter(r['group'] for r in hard if r['action']=='attempt'))
sheet=Image.new('RGB',(8*100,((len(hard)+7)//8)*112))
data={s:np.load(root/str(s)/'empty.npz')['frames'] for s in range(9940,9944)}
for j,r in enumerate(hard):
    im=Image.fromarray(data[r['seed']][r['i']])
    ImageDraw.Draw(im).rectangle(r['target']['box'],outline='cyan')
    x,y=j%8*100,j//8*112
    sheet.paste(im.resize((98,98)),(x,y))
    ImageDraw.Draw(sheet).text((x,y+98),str(r['seed'])+' '+r['group'],'white')
sheet.save(root/'hard.png')
for mode in ['cal','test']:
    a=[r for r in rows if r['split']==mode and r['target']]
    for name,f in [('base',lambda r:True),('heat',lambda r:r['heat']>=.17),('legacy',lambda r:r['legacy']>=.5),('crop',lambda r:r['crop']>=.5),('soft',lambda r:r['crop']>=.5 or r['heat']>=.17),('both',lambda r:r['crop']>=.5 or r['legacy']>=.5)]:
        ok=[r for r in a if f(r)]
        print(mode,name,*[(sum(r['seed']>=9940 for r in b),sum(r['seed']<9940 and not r['red'] for r in b),sum(r['red'] for r in b)) for b in [ok,[r for r in ok if r['action']=='attempt']]])
