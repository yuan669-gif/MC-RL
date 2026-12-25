from pathlib import Path
import json,math,collections
import numpy as np
from PIL import Image,ImageDraw
p=Path(__file__).parent/'native_128/joint03'
im=Image.new('RGB',(8*128,5*148))
for i,(seed,phase) in enumerate([(23,'explore')]+[(j,'wood') for j in (23,149,211,401)]):
 d=p/str(seed)
 r=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()]
 pos=lambda x: tuple(x['state'][k] for k in 'xz')
 a=[x for x in r if x['phase']==phase]
 print(seed,phase,a[0]['tick'],len(a),'max displacement',round(max(math.dist(pos(a[0]),pos(x)) for x in a),2),'rangeY',*[f(x['state']['y'] for x in a) for f in (min,max)],collections.Counter(x['macro'] for x in a).most_common(12))
 f=np.load(d/'frames.npz')
 frames=dict(zip(f['ticks'],f['frames']))
 for j,n in enumerate(np.linspace(0,len(a)-1,8).astype(int)):
  x=a[n];b=(128*j,148*i)
  im.paste(Image.fromarray(frames[x['tick']]),b)
  ImageDraw.Draw(im).text((b[0],b[1]+128),str(seed)+' '+str(x['tick'])+' '+x['macro'],'white')
im.save(p/'audit.jpg',quality=90)
