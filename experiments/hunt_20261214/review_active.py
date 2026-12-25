"""Audit a completed active-probe experiment without loading MineRL or torch."""
import csv
import hashlib
import json
import math
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE / 'native_128'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def save(out, name, rows):
    with (out / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def xz(row):
    return row['xyz'][::2]

def stationary(rows):
    best = 0
    for i, row in enumerate(rows):
        for j in range(i, len(rows)):
            if math.dist(xz(row), xz(rows[j])) > .15:
                break
            best = max(best, j-i+1)
    return best

def contact(frames, i, j, target, title):
    card = Image.new('RGB', (262, 150), '#151924')
    for k, n in enumerate([i, j]):
        if n >= len(frames):
            continue
        view = Image.fromarray(frames[n])
        if not k:
            pen = ImageDraw.Draw(view)
            pen.rectangle(target['box'], outline='#00fff2')
            pen.point((64,64),fill='#ffff40')
        card.paste(view, (2+k*130,20))
    ImageDraw.Draw(card).text((3,3), title, fill='white')
    return card

def audit(run, destination=None):
    OUT = destination or BASE / ('course_hunt_' + run)
    cfg = read(OUT / 'config.json')
    assert cfg['standard_only'] and not cfg['training']
    for name, digest in cfg['hashes'].items():
        archived = OUT/'source'/name
        if run in ('06','07','memory') and name=='active_hunt.py':
            archived = BASE/'source_06'/name
        source = archived if archived.exists() else HERE/name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest, name
    summary, attempts, cards = [], [], []
    for seed in cfg['seeds']:
        path = OUT / str(seed)
        r = read(path / 'result.json')
        rows = [json.loads(s) for s in (path/'trace.jsonl').read_text().splitlines()]
        with np.load(path/'frames.npz') as data:
            frames = data['frames']
            assert frames.shape == (len(rows),128,128,3)
            assert list(data['ticks']) == [x['tick'] for x in rows] == list(range(0,r['ticks'],4))
        assert r['seed']==seed and r['standard_only'] and not r['flat']
        assert not r['supplied_animal'] and r['supplied_sword'] and r['ticks']<=cfg['budget']
        assert (r['end']=='meat')==bool(r['meat'])
        assert Counter(x['action'] for x in rows)==r['actions']
        assert Counter(x['feedback'] for x in rows if 'feedback' in x)==r['feedback']
        assert r['attempts']==[x['tick'] for x in rows if x['action']=='attempt']
        reply = {}
        for row in rows:
            assert bool(row['motion'].get('attack'))==(row['action']=='attempt')
            assert abs(row['motion']['camera'][1])<=7.501
            if 'feedback' in row:
                t = row['attempt_tick']
                assert t in r['attempts'] and t not in reply
                dt = row['tick']-t
                assert dt in (4,8) and (dt==8 or row['feedback']=='flash')
                reply[t]=row
        prev = -100
        for t in r['attempts']:
            i = t//4
            a = rows[i]
            assert a['ready'] and a['centered'] and a['near'] and not a['wolf_conflict']
            assert a['hand']=='wooden_sword' and t-prev>=16
            prev = t
            d = a['target']
            b = reply.get(t,{})
            outcome = b.get('feedback','interrupted')
            j = b.get('tick', t+4)//4
            title = f"{seed} t{t} {d['kind']} {a['evidence']:.2f} {outcome}"
            cards.append(contact(frames, i, j, d, title))
            attempts.append(dict(seed=seed,tick=t,kind=d['kind'],evidence=round(a['evidence'],3),
                base=round(d['score'],3),prior_flash_age=a.get('hit_age'),misses=a['misses'],
                feedback=outcome,pixels=b.get('flash_pixels',''),life=a['life'],
                after=b.get('action',''),page=(len(cards)-1)//24+1))
            if run in ('close','tight'):
                from close_hunt import distance, SCALE
                size=(d['box'][2]-d['box'][0])*(d['box'][3]-d['box'][1])
                needed=(SCALE[d['kind']]/2)**2*(1+((d['cx']-64)**2+(d['cy']-64)**2)/1024)**1.5
                if run=='tight':
                    assert cfg['area_multiplier']==4
                    needed*=4
                    assert abs(needed-d['min_area'])<1e-6
                assert size>=needed and math.isclose(d['range_estimate'],distance(d),rel_tol=1e-12)
                assert max(d['range_estimate'],distance(d))<=(1 if run=='tight' else 2)
                attempts[-1].update(area=round(size,2),required=round(needed,2),
                                    range_estimate=round(distance(d),3))
        summary_row = dict(seed=seed,ticks=r['ticks'],end=r['end'],items=int(sum(r['meat'].values())),
             life=round(r['life'],2),seen=r['seen'],swings=len(r['attempts']),
             flashes=r['feedback'].get('flash',0),miss=r['feedback'].get('no_flash',0),
             interrupted=len(r['attempts'])-len(reply),after_flash=sum(
                 x['action']=='attempt' and x.get('hit_age') is not None and x['hit_age']<=48 for x in rows),
             avoid_wolf=r['actions'].get('avoid_wolf',0),max_idle=stationary(rows),
             max_dist=round(max(math.dist(xz(rows[0]),xz(x)) for x in rows),1))
        summary_row.update(wolf_skip=sum(bool(x.get('wolf_skip')) for x in rows),
                           chase=sum(bool(x.get('chase')) for x in rows),
                           explore=r['actions'].get('explore',0),
                           survey=r['actions'].get('survey',0))
        if run=='memory':
            summary_row['skip_decisions']=sum(x.get('memory_skips',0)>0 for x in rows)
        priors={'06':('04','05'),'07':('04','05','06'),'memory':('04','05','06','07')}
        if run in ('close','tight'):
            priors['close']=priors['memory']
            priors['tight']=priors['close']+('close',)
            if run=='tight':
                for x in rows:
                    if 'target' in x:
                        d=x['target']
                        assert x['near']==(d['box_area']>=d['min_area'])
            small=[x for x in rows if x.get('centered') and not x.get('near')]
            assert not any(x['motion'].get('attack') for x in small)
            summary_row.update(small_centered=len(small),
                small_walk=sum(x['motion'].get('forward',0) for x in small),
                collect_steps=sum(x['action'] in ('drop_search','drop_wait') for x in rows),
                last_action=rows[-1]['action'])
        for prior in priors[run]:
            folder = BASE / ('course_hunt_'+prior) / str(seed)
            old = read(folder/'result.json')
            with (folder/'trace.jsonl').open() as f:
                first = json.loads(next(f))
            summary_row.update({'items_'+prior:int(sum(old['meat'].values())),
                                'swings_'+prior:len(old['attempts']),
                                'spawn_diff_'+prior:round(math.dist(xz(first),xz(rows[0])),2)})
            if run in ('close','tight') and prior in ('07','close'):
                summary_row['flash_'+prior]=old['feedback'].get('flash',0)
        summary.append(summary_row)
        if destination is not None:
            summary_row.update(sky_reject=sum(x['sky_reject'] for x in rows),
                               wolf_observe=r['actions'].get('wolf_observe',0),
                               wolf_leave=r['actions'].get('wolf_leave',0),
                               look_again=r['actions'].get('look_again',0))
        print(seed, r['end'], r['meat'], r['feedback'],Counter(r['actions']).most_common(5))
    save(OUT,'summary.csv',summary)
    if attempts:
        save(OUT,'attempts.csv',attempts)
    for start in range(0,len(cards),24):
        page = cards[start:start+24]
        canvas = Image.new('RGB',(262*4,150*math.ceil(len(page)/4)), '#151924')
        for k,card in enumerate(page):
            canvas.paste(card,(262*(k%4),150*(k//4)))
        canvas.save(OUT / f'pairs_{1+start//24}.png')
    for key in ('items','swings','flashes','miss','interrupted','after_flash','items_04','swings_04','items_05','swings_05'):
        print(key, sum(x[key]>0 for x in summary), 'maps', sum(x[key] for x in summary), 'total')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',choices=('06','07','memory','close','tight'),nargs='?',default='06')
    audit(parser.parse_args().run)
