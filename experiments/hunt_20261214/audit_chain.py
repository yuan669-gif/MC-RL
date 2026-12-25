from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
base=Path(__file__).parent/'native_128/joint07'
out=Image.new('RGB',(8*128,5*146))
for seed,groups in [(149,[[314,322,327,333,334,335,336,337]]),(211,[[70,77,78,79,83,88,89,90],[445,452,457,458,464,470,471,472],[566,574,575,579,584,586,590,596],[600,610,620,630,640,650,657,662]])]:
 d=base/str(seed)
 a=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
 f=np.load(d/'frames.npz')
 frames=dict(zip(f['ticks'],f['frames']))
 for j,ids in enumerate(groups):
    y=146*(j+int(seed==211))
    for col,i in enumerate(ids):
        r=a[i];x=col*128
        out.paste(Image.fromarray(frames[r['tick']]),(x,y))
        ImageDraw.Draw(out).text((x,y+128),str(r['tick'])+' '+r['macro'],'white')
        if r['detail'].get('target'):print(r['tick'],r['detail']['target'])
out.save(base/'chain.png')
