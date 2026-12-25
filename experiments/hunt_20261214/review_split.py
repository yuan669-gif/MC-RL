"""Read-only replay of split detector and species classifier, with error breakdown."""
from collections import Counter
import csv
import json
import numpy as np
from PIL import Image,ImageDraw
from train_split import RUN,VALID,RETAIN,FRESH,MOVING_EVAL,digest
from split_rgb import load_split,cache_for,infer,PARENT02
from species_calibration import NAMES,evaluate
from hunt_probe import guard,HERE


def main():
    guard()
    out = HERE/'flock_audit_03'
    out.mkdir(exist_ok=True)
    cfg = json.loads((RUN/'config.json').read_text())
    data = json.loads((RUN/'validation.json').read_text())
    pick = json.loads((RUN/'selection.json').read_text())
    history = list(map(json.loads,(RUN/'history.jsonl').read_text().splitlines()))
    assert [r['epoch'] for r in history]==list(range(1,cfg['epochs']+1))
    for k,m in [('detector','detection_score'),('species','species_score')]:
        best = max(history,key=lambda r:r[m])
        assert (best['epoch'],best[m])==(pick[k]['epoch'],pick[k]['score'])
    ids = sum(cfg['splits'].values(),[])
    assert len(set(ids))==len(ids) and cfg['parent02']==digest(PARENT02)
    for key,folder in [('hashes','background_02'),('moving_hashes','flock')]:
        for seed,sha in cfg[key].items():
            assert digest(HERE/folder/f'world_{seed}.npz')==sha
    (visual,t,_,_),classifier = load_split(RUN/'candidate.pt')
    assert t==data['threshold']==pick['detector']['threshold']
    rows,review = [],[]
    for split,seeds in [('validation',VALID+RETAIN),('fresh',FRESH),('moving',(MOVING_EVAL,))]:
        cache = cache_for(visual,seeds)
        pred = infer(visual.verifier,classifier,cache)
        for cutoff,key in [(t,'split'),(.17,'fixed_017')]:
            assert evaluate(pred,cutoff)==data[split][key]
        covered = set(cache['index'][cache['hit']])
        for i,(seed,idx,group,im,mask) in enumerate(cache['data']):
            truth = NAMES[pred['truth'][i]]
            name = NAMES[pred['kind'][i]]
            s = float(pred['score'][i])
            hit = bool(pred['hit'][i])
            j = pred['best'][i]
            x,y = map(int,cache['xy'][j]) if j>=0 else (-1,-1)
            if truth=='empty':
                reason = 'false_alarm' if s>=t else 'correct_rejection'
            elif i not in covered:
                reason = 'proposal_missed'
            elif not hit:
                reason = 'off_target'
            elif s<t:
                reason = 'below_threshold'
            elif name!=truth:
                reason = 'wrong_species'
            else:
                reason = 'correct'
            row = dict(split=split,seed=seed,index=idx,group=group,truth=truth,kind=name,
                       x=x,y=y,score=s,hit=hit,accepted=s>=t,reason=reason)
            rows.append(row)
            if split=='validation' and (reason=='false_alarm' or
                                        (truth in ('cow','pig') and reason!='correct')):
                review.append((row,im,mask))
    with (out/'frames.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    sheet = Image.new('RGB',(6*144,((len(review)+5)//6)*178),'#182030')
    draw = ImageDraw.Draw(sheet)
    for j,(r,im,mask) in enumerate(review):
        a,b = (j%6)*144,(j//6)*178
        sheet.paste(Image.fromarray(im).resize((144,144),0),(a,b))
        if mask is not None:
            v,u = np.nonzero(mask)
            draw.rectangle((a+min(u)*2.25,b+min(v)*2.25,a+(max(u)+1)*2.25,b+(max(v)+1)*2.25),outline='cyan')
        if r['x']>=0:
            x,y = a+r['x']*2.25,b+r['y']*2.25
            draw.ellipse((x-5,y-5,x+5,y+5),outline='orange',width=2)
        draw.text((a+1,b+145),f"{r['seed']} #{r['index']} {r['truth']}",fill='white')
        draw.text((a+1,b+160),f"{r['kind']} {r['score']:.3f} "+('pass' if r['accepted'] else 'skip'),fill='white')
    sheet.save(out/'review.png')
    for key in ['cow','pig','small','early']:
        print(key,Counter((r['reason'],r['kind']) for r in rows if r['split']=='validation' and r['group']==key))
    print('MATCH',len(rows))


if __name__=='__main__':
    main()
