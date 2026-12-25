"""Freeze RGB candidates for offline policy comparisons; never train."""
from probe_near03 import *
from active_hunt import WEIGHT,CROP,digest
from yolo03_adapter import Yolo03Vision
from yolo03_data import load_new_frames
from yolo02_data import local_eval_records,CLASSES
from PIL import Image,ImageDraw
import hashlib
def frames(seed):
    with np.load(OUT/str(seed)/'pairs.npz') as a:
        for i,(im,bg,k,g,d,b) in enumerate(zip(*[a[key] for key in ('im','bg','kind','group','d','box')])):
            yield im,str(k),str(g),b.tolist(),float(d)
            yield bg,'empty',str(g),[],float(d)
    cal=seed==SEEDS[0]
    old=local_eval_records((9412,9413) if cal else (9414,9415),())
    for f in old:
        if any(k==4 for b,k in f['objects']):
            yield f['image'],'wolf','old_wolf',[],0.
    for f in load_new_frames():
        if f['split']!=('cal' if cal else 'test'):continue
        if f['group'] in ('water_empty','other_empty'):
            yield f['image'],'empty',f['group'],[],0.
        elif f['group']=='water_prey':
            b,k=f['objects'][0]
            yield f['image'],CLASSES[k],f['group'],b,0.

def run(seed):
    guard()
    cfg=json.loads((RUN/'FROZEN_SELECTION.json').read_text())
    data=[]
    pics=[]
    for im,k,g,b,d in frames(seed):
        data.append(dict(k=k,g=g,b=b,d=d))
        pics.append(im)
    path=OUT/str(seed)
    for name,file in [('B_final',WEIGHT),('yolo03',RUN/'weights/yolo03.pt')]:
        assert digest(file)==cfg['weights'][name]['sha256']
        vis=Yolo03Vision(file,use_water=True,penalty=0.)
        for item,im in zip(data,pics):item[name]=vis(im)
        print(seed,name,len(pics),flush=True)
        del vis
    (path/'cache.json').write_text(json.dumps(data))
    np.savez_compressed(path/'rgb.npz',im=pics)
    sheet=Image.new('RGB',(10*100,12*100))
    for i,(im,r) in enumerate(zip(pics[::2],data[::2])):
        if r['g'] not in ('shore','land'):break
        pic=Image.fromarray(im)
        pen=ImageDraw.Draw(pic)
        pen.rectangle(r['b'],outline='yellow')
        pen.text((2,2),str(i)+r['k'],fill='white',stroke_width=1,stroke_fill='black')
        sheet.paste(pic.resize((100,100)),(i%10*100,i//10*100))
    sheet.save(path/'qa.jpg',quality=91)
if __name__=='__main__':
    run(int(sys.argv[1]))
