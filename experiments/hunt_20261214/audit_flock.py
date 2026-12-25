"""Offline replay of the saved verifier. Does not update gates or weights."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
import torch
from hunt_probe import HERE, guard, load_models
from flock_data import VALID, RETAIN, validation
from flock_model import load_flock
from train_flock import select

RUN = HERE/'flock_train_01'
OUT = HERE/'flock_audit_01'
SHEEP = ('near','early','small','later')


@torch.inference_mode()
def forward(visual,frames):
    from mc_rl.hunt_local_verifier import local_crop
    out = []
    for start in range(0,len(frames),32):
        batch = frames[start:start+32]
        heat = visual.scores(torch.as_tensor(batch)).numpy()
        y,x = np.unravel_index(heat.reshape(len(batch),-1).argmax(1),(32,32))
        crops = [local_crop(im,((u+.5)/32,(v+.5)/32)) for im,u,v in zip(batch,x,y)]
        probs = visual.verifier(torch.as_tensor(np.stack(crops))).softmax(-1).numpy()
        for j,(u,v) in enumerate(zip(x,y)):
            kind = ['background','cow','pig','sheep'][probs[j].argmax()]
            out.append((int(u*2+1),int(v*2+1),float(heat[j,v,u]),kind))
    return out


def summarize(rows,model,threshold):
    stats = {}
    for row in rows:
        score = row[model+'_score']
        hit = row[model+'_hit']
        group = row['group']
        species = 'sheep' if group in SHEEP else group
        for key in {group,species,str(row['world'])+'/'+group,str(row['world'])+'/'+species}:
            d = stats.setdefault(key,Counter(n=0,localized=0,wrong=0,high_wrong=0,typed=0))
            d['n'] += 1
            d['localized'] += int(score>=threshold and hit)
            d['wrong'] += int(score>=threshold and not hit)
            d['high_wrong'] += int(score>=.7 and not hit)
            d['typed'] += int(score>=threshold and hit and row[model+'_kind']==species)
    return stats


def render(rows,frames,threshold):
    ids = [j for j,r in enumerate(rows) if r['group']=='empty' and
           max(r['old_score'],r['new_score'])>=threshold]
    sheet = Image.new('RGB',(4*192,((len(ids)+3)//4)*228),'#172036')
    draw = ImageDraw.Draw(sheet)
    for k,j in enumerate(ids):
        r = rows[j]
        x,y = (k%4)*192,(k//4)*228
        sheet.paste(Image.fromarray(frames[j]).resize((192,192),0),(x,y))
        for model,color in [('old','cyan'),('new','orange')]:
            if r[model+'_score']<threshold:
                continue
            a,b = x+r[model+'_x']*3,y+r[model+'_y']*3
            draw.rectangle((max(x,a-8),max(y,b-8),min(x+191,a+8),min(y+191,b+8)),outline=color,width=2)
        draw.text((x+3,y+193),f"{r['world']} #{r['index']}  {r['new_kind']}",fill='white')
        draw.text((x+3,y+209),f"old {r['old_score']:.3f}  new {r['new_score']:.3f}",fill='white')
    sheet.save(OUT/'empty.png')


def main():
    guard()
    cfg = json.loads((RUN/'config.json').read_text())
    best = json.loads((RUN/'selection.json').read_text())
    history = list(map(json.loads,(RUN/'history.jsonl').read_text().splitlines()))
    assert [r['epoch'] for r in history]==list(range(1,cfg['epochs']+1))
    assert all(select(r['validation'],cfg['baseline'])==(r['eligible'],r['selection_score']) for r in history)
    assert best==max(history,key=lambda r:(r['eligible'],r['selection_score']))
    old,threshold,_,_ = load_models()
    new,level,_,_ = load_flock(RUN/'candidate.pt')
    assert threshold==level==cfg['threshold']
    records = [(seed,i,*row) for seed in VALID+RETAIN for i,row in enumerate(validation(seed))]
    frames = np.stack([r[3] for r in records])
    rows = [dict(world=seed,index=i,group=kind) for seed,i,kind,_,_ in records]
    stats = {}
    for model,visual,expected in [('old',old,cfg['baseline']),('new',new,best['validation'])]:
        for row,record,(x,y,score,kind) in zip(rows,records,forward(visual,frames)):
            mask = record[-1]
            hit = mask is not None and bool(mask[max(y-2,0):y+3,max(x-2,0):x+3].any())
            for key,value in dict(x=x,y=y,score=score,kind=kind,hit=hit).items():
                row[model+'_'+key] = value
        stats[model] = summarize(rows,model,threshold)
        for key,d in expected.items():
            for metric in ('n','localized','wrong','high_wrong'):
                assert d[metric]==stats[model][key][metric],(model,key,metric,d,stats[model][key])
    levels = {}
    for t in [.17,.25,.35,.45,.55,.65,.7]:
        summary = summarize(rows,'new',t)
        levels[str(t)] = {k:summary[k] for k in ('sheep','small','near','cow','pig','empty')}
        print(t,[summary[k]['localized'] for k in ('sheep','small','near','cow','pig')],summary['empty']['wrong'])
    OUT.mkdir(exist_ok=True)
    render(rows,frames,threshold)
    with (OUT/'frames.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    stats.update(epoch=best['epoch'],eligible_epochs=[r['epoch'] for r in history if r['eligible']],
                 threshold=threshold,exploratory=levels,
                 sha256=hashlib.sha256((RUN/'candidate.pt').read_bytes()).hexdigest())
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2))
    print('MATCH',len(rows),best['epoch'],stats['eligible_epochs'])


if __name__=='__main__':
    main()
