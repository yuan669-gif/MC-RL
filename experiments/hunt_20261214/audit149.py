from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path(__file__).parent/'native_128/joint06/149'
a=[json.loads(l) for l in open(p/'trace.jsonl')]
f=np.load(p/'frames.npz')
by=dict(zip(f['ticks'],f['frames']))
im=Image.new('RGB',(128*6,146*6))
for j,i in enumerate([0,2,3,4,5,6,11,12,13,14,33,38,62,63,70,72,73,74,366,367,368,370,372,374,375,376,377,378,379,380,465,468,473,489,491,492]):
 r=a[i];d=r['detail'];s=r['state'];v=Image.fromarray(by[r['tick']])
 draw=ImageDraw.Draw(v)
 if d.get('yolo_trunk'):draw.rectangle(d['yolo_trunk'][:4],outline='yellow')
 if d.get('target'):
  b=d['target'];x=b['x']*2+1;y=b['y']*2+1
  draw.ellipse((x-3,y-3,x+3,y+3),outline='red')
 draw.point((64,64),fill='white')
 x,y=j%6*128,j//6*146
 im.paste(v,(x,y))
 ImageDraw.Draw(im).text((x,y+128),str(r['tick'])+' '+r['macro'],'white')
 if 366<=i<=380:print(i,s['dirt'],s['log'],s['hand'],d.get('target'))
im.save(p/'inspection.png')
