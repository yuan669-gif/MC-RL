from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
ROOT=Path(__file__).resolve().parents[2]
H=ROOT/'experiments/hunt_20261214/native_128'
D=ROOT/'diagnostics'
def draw(rows,name):
    im=Image.new('RGB',(8*132,144*((len(rows)+7)//8)))
    pen=ImageDraw.Draw(im)
    for j,(f,meta) in enumerate(rows):
        x,y=j%8*132,j//8*144
        im.paste(Image.fromarray(f).resize((128,128)),(x,y))
        pen.text((x,y+128),str(j)+'  '+str(meta[0]),'white')
        for i in (32,64,96):
            pen.line((x+i,y+128,x+i,y+130),'yellow')
            pen.line((x+128,y+i,x+130,y+i),'yellow')
    im.save(name+'.png')
def read(p,count):
    a=np.load(p)
    f=a['frames'] if 'frames' in a else a['pov']
    seed=int(p.stem if p.stem.isdigit() else p.parent.name.split('_')[-1])
    return [(f[i],(seed,p.relative_to(ROOT).as_posix(),int(i))) for i in np.linspace(1,len(f)-2,count).astype(int)]
def pages():
    yield 'j',sum([read(p,10) for p in sorted((D/'wood_single_failure_20261212/crown_harvest').glob('*/frames.npz'))],[])
    yield 'e',sum([read(p,10) for p in sorted((D/'wood_generalization_20261212').glob('*/*/frames.npz'))],[])
    yield 'f',sum([read(p,10) for p in sorted((H/'yolo_02_prep/local_yolo02').glob('*.npz'))],[])
    yield 'g',sum([read(p,10) for p in sorted((H/'field_03').glob('*/frames.npz'))],[])
    yield 'a',sum([read(p,10) for p in sorted((H/'field_02').glob('*/frames.npz'))],[])
    yield 'b',sum([read(p,10) for p in sorted((H/'edges_01').glob('*.npz'))],[])
    for n,d in [('c','wood_fresh_33801_33806'),('d','wood_holdout_33901_33906')]:
        yield n,sum([read(p,10) for p in sorted((D/d).glob('*/frames.npz'))],[])
if __name__=='__main__':
    for name,rows in pages():draw(rows,name)
