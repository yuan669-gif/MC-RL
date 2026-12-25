"""Check the serial ten-seed diagnostic and export compact visual evidence."""
import ast
from collections import Counter
import csv
import hashlib
import json
import numpy as np
from PIL import Image,ImageDraw
import review_field_native as review
from vegetation import vegetation

ROOT = review.HERE.parents[1]
OUT = review.HERE/'native_128/course_hunt_01'
LOG = ROOT/'logs/course_hunt_01.log'


def panel(out,tiles,cols):
    if not tiles:
        return
    image = Image.new('RGB',(cols*132,((len(tiles)+cols-1)//cols)*154),'#192434')
    draw = ImageDraw.Draw(image)
    for j,(im,seed,r) in enumerate(tiles):
        x,y = j%cols*132,j//cols*154
        image.paste(Image.fromarray(im),(x,y))
        if r['raw_score']>=.45:
            u,v = r['native_xy']
            color = '#fc9860' if r['reject'] else '#56f3c2'
            draw.ellipse((x+u-5,y+v-5,x+u+5,y+v+5),outline=color,width=2)
        draw.text((x+2,y+131),f"{seed} t{r['tick']} {r['reject'] or r['action']}",fill='#eef5ff')
    image.save(out)


def main():
    review.OUT = OUT
    review.CFG = cfg = json.loads((OUT/'config.json').read_text())
    for k,v in cfg['files'].items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v
    parsed = ast.parse((ROOT/'upstream/survive_day/constants.py').read_text(encoding='utf-8-sig'))
    seeds = next(list(ast.literal_eval(n.value)) for n in parsed.body
                 if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='EVAL_SEEDS')
    assert cfg['new']==seeds and len(seeds)==10 and cfg['threshold']==.45
    events = [s.split()[:2] for s in LOG.read_text(errors='replace').splitlines()
              if s.startswith(('START ','RESULT ','CLOSED '))]
    assert events==[[e,str(s)] for s in seeds for e in ('START','RESULT','CLOSED')]
    reports,attempts,examples,route = [],[],[],[]
    for seed in seeds:
        path = OUT/str(seed)
        item = review.check(seed)
        rows = review.trace(path)
        with np.load(path/'frames.npz') as z:
            ims = z['frames']
        raw = Counter()
        vetoes = []
        for i,(im,r) in enumerate(zip(ims,rows)):
            active = not r.get('suppressed')
            reason = vegetation(im,*r['native_xy']) if r['raw_score']>=.45 else ''
            assert reason==r['reject']
            assert r['seen']==bool(active and not reason and r['raw_score']>=.45)
            if active and r['raw_score']>=.45:
                raw[reason]+=1
                if reason:
                    vetoes.append(i)
            if r['action']=='attempt':
                attempts.append((im,seed,r))
        selected = []
        for j in sorted(vetoes,key=lambda j:-rows[j]['raw_score']):
            if all(abs(i-j)>=12 or rows[i]['reject']!=rows[j]['reject'] for i in selected):
                selected.append(j)
            if len(selected)==6:
                break
        examples.extend((ims[j],seed,rows[j]) for j in sorted(selected))
        panel(path/'filtered.png',[(ims[j],seed,rows[j]) for j in vetoes],8)
        route.extend((ims[j],seed,rows[j]) for j in np.linspace(0,len(rows)-1,6,dtype=int))
        shifts = sum(bool(r.get('timeout')) for r in rows)
        item.update(raw=sum(raw.values()),birch=raw['birch'],leaves=raw['leaves'],
                    flower=raw['flower'],reject=len(vetoes),shifts=shifts)
        assert item['raw']==item['reject']+item['seen']
        reports.append(item)
        print(seed,item['ticks'],item['end'],item['items'],item['attempts'],raw,shifts)
    panel(OUT/'attempts.png',attempts,7)
    panel(OUT/'filtered.png',examples,6)
    panel(OUT/'route.png',route,6)
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=reports[0])
        writer.writeheader()
        writer.writerows(reports)
    print('TOTAL',{k:sum(r[k] for r in reports) for k in
                   ('raw','reject','birch','flower','leaves','seen','attempts','meat','decisions')})
    print('SUCCESS',sum(r['end']=='meat' for r in reports),'of',len(seeds))


if __name__=='__main__':
    main()
