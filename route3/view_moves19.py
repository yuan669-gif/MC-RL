import numpy as np,json
from PIL import Image
from pathlib import Path
dst=Image.new('RGB',(960,480))
for j,seed in enumerate([78101,78201]):
 p=Path('route3/movement19')/str(seed)
 z=np.load(p/'frames.npz'); frames=z['frames'];ticks=z['ticks']
 print(seed,len(ticks),ticks[-1])
 a=[q for q in map(json.loads,(p/'trace.jsonl').open()) if q['macro']=='explore']
 for i in range(12):
    q=a[i*(len(a)-1)//11]
    im=frames[np.abs(ticks.astype(int)-q['tick']).argmin()]
    dst.paste(Image.fromarray(im).resize((160,120)),(i%6*160,j*240+i//6*120))
 print([(q['tick'],round(q['state']['yaw']),q['detail'].get('sent_jump')) for q in a[::max(1,len(a)//10)]])
dst.save('route3/movement19/scenes.jpg')
