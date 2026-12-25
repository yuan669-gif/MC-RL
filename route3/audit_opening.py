"""Offline audit for capped natural-spawn tests. Never imports the policy or starts a game."""
import argparse
import base64
from collections import Counter
import html
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def xy(row):
    return tuple(row['state'][k] for k in ('x','z'))


def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])


def audit(root,seed,revision):
    p=root/str(seed)
    result=read(p/'result.json')
    assert result['revision']==revision and result['seed']==seed
    assert result['ticks']==2400 or result['done']
    with (p/'trace.jsonl').open(encoding='utf8') as f:
        rows=list(map(json.loads,f))
    times=result['times']
    marks=result['marks']
    phases=result['transitions']
    data=dict(seed=seed,ticks=result['ticks'],spawn=result['spawn'],logs=result['peak_logs_by_2400'],
              first=times.get('log1'),third=times.get('log3'),distance=marks['explore'].get('dist32'),
              radius=round(result['radius1600'],2),table=times.get('table'),placed=times.get('placed'),
              pick=times.get('pickaxe'),meat=times.get('meat'),life=result['final']['life'],
              scores={k:v['score'] for k,v in result['skills'].items()},
              tasks={k:v['success'] for k,v in result['skills'].items()},
              cuts=Counter(a['reason'] for a in result['attempts']),
              opening=result['opening']['events'],visual=result['visual_counts'])
    h=[r for r in rows if r['phase']=='hunt']
    if not h:return data,rows
    line=result.get('hunt_line',{})
    start=line.get('start',h[0]['tick'])
    end=next((x['end'] for x in phases if x['phase']=='hunt'),result['ticks'])
    origin=xy(h[0])
    if 'origin' in line:origin=line['origin'][0],line['origin'][2]
    radius=max(distance(origin,xy(r)) for r in h)
    targets=[r for r in h if r['detail'].get('target')]
    attacks=[r for r in h if r['detail'].get('sent_attack')]
    alerts=[r for r in h if r['detail'].get('wolf_boxes')]
    turns=[r for r in h if r['macro'] in ('survey','turn')]
    data['hunt']=dict(start=start,end=end,duration=end-start,observed=len(h),
        radius=round(radius,2),displacement=round(distance(origin,xy(h[-1])),2),
        actions=Counter(r['macro'] for r in h),
        targets=Counter(r['detail']['target']['kind'] for r in targets),
        attacks=[dict(tick=r['tick'],kind=(r['detail'].get('target') or {}).get('kind'),
                      displacement=round(distance(origin,xy(r)),2)) for r in attacks],
        feedback=Counter(r['detail']['feedback'] for r in h if r['detail'].get('feedback')),
        alerts=len(alerts),turns=len(turns),wolf_turns=sum(bool(r['detail'].get('wolf_boxes')) for r in turns),
        detours=line.get('detours'),hits=line.get('hits',[]))
    return data,rows


def choose(rows,data):
    selected={}
    def add(r,tag):
        if r:selected.setdefault(r['tick'],(r,tag))
    hunt=[r for r in rows if r['phase']=='hunt']
    if hunt:
        add(hunt[0],'开始狩猎')
        for r in hunt:
            if r['detail'].get('sent_attack'):add(r,'挥剑')
            if r['detail'].get('feedback')=='flash':add(r,'受击反馈')
        for key,pred in [('瞄准',lambda r:r['detail'].get('target')),
                         ('狼警报',lambda r:r['detail'].get('wolf_boxes')),
                         ('横向扫视',lambda r:r['macro']=='survey')]:
            add(next((r for r in hunt if pred(r)),None),key)
        add(hunt[-1],'最后记录')
        source=hunt
    else:
        source=rows
        for t in (999,1599):
            add(min(rows,key=lambda r:abs(r['tick']-t)),'阶段切换前后')
        add(rows[-1],'最后记录')
    for f in (0,.25,.5,.75,.9):
        if len(selected)>=6:break
        add(source[int(f*(len(source)-1))],'')
    return sorted(selected.items())


def gallery(p,rows,data):
    with np.load(p/'frames.npz') as z:
        frames,ticks=z['frames'],z['ticks']
    lookup={int(t):i for i,t in enumerate(ticks)}
    cards=[]
    for t,(r,tag) in choose(rows,data):
        if t not in lookup:continue
        im=Image.fromarray(frames[lookup[t]])
        d=r['detail']
        box=(d.get('target') or {}).get('box')
        if box:ImageDraw.Draw(im).rectangle(box,outline='#ffdf52')
        buf=io.BytesIO()
        im.save(buf,'PNG')
        url=base64.b64encode(buf.getvalue()).decode()
        if box:tag+=' '+str(d['target'].get('kind',''))
        label=html.escape(str(t)+' '+tag)
        cards.append(f'<figure><img src="data:image/png;base64,{url}"><figcaption>{label}<br>{html.escape(r["macro"])}</figcaption></figure>')
    return ''.join(cards)


def report(root):
    cfg=read(root/'config.json')
    assert cfg.get('ticks')==2400
    summary=[]
    cards=[]
    body=[]
    for seed in sorted(cfg['seeds']):
        data,rows=audit(root,seed,cfg['revision'])
        summary.append(data)
        h=data.get('hunt')
        subtitle='本局未进入狩猎'
        if h:
            subtitle=f"第 {h['start']} 刻进入狩猎，持续 {h['duration']} 刻。最远离狩猎起点 {h['radius']} 格。记录到 {len(h['attacks'])} 次攻击和 {h['feedback'].get('flash',0)} 次受击反馈。"
        head=f'<section id="s{seed}"><h2>{seed} 号</h2><p>{subtitle}</p>'
        cards.append(head+'<div class="strip">'+gallery(root/str(seed),rows,data)+'</div><p><a href="#top">回到总表</a> · <a href="'+str(seed)+'/result.json">单局数据</a></p></section>')
        cells=[data[k] for k in ('first','third','distance','table','placed','pick')]
        cells.extend([h['duration'] if h else None,data['meat']])
        values=''.join('<td>'+('—' if n is None else str(n))+'</td>' for n in cells)
        body.append(f'<tr><td><a href="#s{seed}">{seed}</a></td><td>{data["logs"]}</td>{values}</tr>')
    (root/'opening_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    nums=[sum(s['tasks'][k] for s in summary) for k in ('wood','explore','craft','tools')]
    n=len(summary)
    scores=''.join(f'<div><b>{k}</b><strong>{v} / {n}</strong></div>' for k,v in zip(('三木','探索 32 格','放工作台','木镐'),nums))
    page="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>课程地图 · 开局与狩猎复盘</title><style>
body{background:#f6f5f0;color:#1b3333;max-width:1120px;margin:auto;padding:3vw;font:16px/1.6 system-ui;font-variant-numeric:tabular-nums}a{color:#006c68}h1,h2{margin-bottom:0}p{color:#475859}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}nav div{background:#114e4d;padding:1em;color:white}strong{display:block;font-size:2em;color:#d0f8db}table{width:100%;background:white;white-space:nowrap;border-collapse:collapse;text-align:right}td,th{border-bottom:1px solid #d8ded6;padding:.5em}th{background:#e3ece6}article{overflow:auto}section{border-top:2px solid #bcc9c3;margin-top:2em}.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(148px,1fr));gap:10px}figure{background:white;margin:0}img{width:100%;image-rendering:pixelated}figcaption{padding:0 .5em .5em;font-size:14px}</style>
<body id="top"><h1>课程地图 · 前 2400 刻</h1>
<p>自然出生，标准观测，冻结权重。探索截止第 1600 刻。合成与工具只统计截至第 2400 刻的完成情况。</p>
<nav>"""+scores+"""</nav><p>点击地图编号查看关键画面。峰值为背包内原木数量，其余数字为游戏刻。横线表示本次观察期内没有记录到该事件。</p>
<article><table><thead><tr><th>地图</th><th>峰值</th><th>首木</th><th>三木</th><th>32 格</th><th>做工作台</th><th>放工作台</th><th>木镐</th><th>狩猎时长</th><th>肉入包</th></tr></thead>
<tbody>"""+''.join(body)+"""</tbody></table></article>
<p>黄框表示控制器选择的目标。标签和狼警报来自模型，可能误判。狩猎时限为第 6000 刻，本轮仅观察开局。受击反馈来自画面变红，击杀和肉入包需分别确认。</p>"""+''.join(cards)+'</body></html>'
    (root/'opening.html').write_text(page,encoding='utf8')
    print('completed',n,'wood explore craft tools',nums)
    for d in summary:
        h=d.get('hunt',{})
        print(d['seed'],*[d[k] for k in ('first','third','logs','distance','table','placed','pick','meat')],str(d['cuts']),h.get('duration'),h.get('radius'),h.get('targets'),h.get('attacks'),h.get('feedback'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    report(parser.parse_args().folder)
