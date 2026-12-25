"""Summarize completed sprint runs. Keep replayed starts separate from natural seeds."""
import argparse
import json
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def extract(folder, r):
    events = r['times']
    start=r['spawn']
    m = r['mining']
    logs = r['marks'].get('wood',{})
    with (folder/'trace.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(l) for l in f]
    flat = next((x['tick'] for x in rows if x['phase']=='mine' and x['detail'].get('flat')),None)
    strike = next((x for x in rows if x['phase']=='mine' and x['macro']=='chop'),None)
    lateral = None
    if strike:
        axis='z' if round(strike['detail']['heading']/90)%2 else 'x'
        lateral=round(strike['state'][axis]%1,4)
    return dict(seed=r['seed'],spawn=start,ticks=r['ticks'],life=r['final']['life'],
                explore=r['marks']['explore'].get('dist32'),first=events.get('log1'),
                wood=logs.get('log3'),eventual=events.get('log3'),table=events.get('placed'),
                pick=events.get('pickaxe'),meat=events.get('meat'),ate=events.get('ate'),
                mine=m['start'],lane=lateral,stone=m['times'].get('cobblestone'),flat=flat,
                coal=m['times'].get('coal'),torch=m['times'].get('placed'),
                shelter=r['marks']['nightfall'].get('shelter'),
                day=r['reached_day'],scores={k:v['score'] for k,v in r['skills'].items()},
                early=r.get('early_wood',[]),near=r.get('near_actions',{}),
                corrections=r.get('hunt_corrections',{}),sprint=r.get('actual_sprints'),
                first_near=next((x['tick'] for x in rows if x['detail'].get('wood_action')=='near_model_cut'),None),
                attempts=dict(Counter(x['reason'] for x in r['attempts'])))


def review(path):
    cfg=read(path/'config.json')
    arm=cfg.get('brush_source') or cfg['pose']
    pairs=[]
    for seed in cfg['seeds']:
        cur=path/str(seed)
        r=read(cur/'result.json')
        assert r['revision']==cfg['revision'] and r['seed']==seed
        new=extract(cur,r)
        row=dict(new=new)
        if arm!='natural':
            old=(HERE if cfg.get('brush_source') else HERE/'coal/arms01')/arm/str(seed)
            prev=extract(old,read(old/'result.json'))
            row.update(old=prev,match=prev['spawn']==new['spawn'])
        pairs.append(row)
    (path/'comparison.json').write_text(json.dumps(pairs,indent=2),encoding='utf8')
    keys=['explore','first','wood','eventual','table','pick']
    names=['32 格','首木','限时三木','整局三木','放工作台','木镐']
    if cfg['stop']!='wood':
        keys.extend(['meat','ate','mine','stone','flat','coal','torch'])
        names.extend(['肉','进食','入矿','圆石','平挖','煤','放火把'])
    if cfg['stop']=='full':
        keys.extend(['shelter','day'])
        names.extend(['日落前封顶','整日存活'])
    note=('自然出生' if arm=='natural' else f'复用上一轮 {arm} 组出生位姿。动物、时间和世界更新可能有差异')
    text=[f'# {path.name} 联调记录','',f'{note}。标准观测，空背包。本地诊断。只显示当前测试范围内的里程碑刻数。','',
          '|地图|版本|'+'|'.join(names)+'|','|---|---|'+'---:|'*len(keys)]
    for pair in pairs:
        for version,label in [('old','之前'),('new','新版')]:
            if version not in pair:continue
            v=pair[version]
            text.append(f"|{v['seed']}|{label}|"+'|'.join(str(v[k]) if v[k] is not None else '—' for k in keys)+'|')
    for version,label in [('old','之前'),('new','新版')]:
        if version not in pairs[0]:continue
        total=[sum(bool(p[version][k]) for p in pairs) for k in keys]
        text.append(f'|成功局数|{label}|'+ '|'.join(map(str,total))+'|')
    if arm!='natural':
        text+=['',f"首帧出生位姿完全相同 {sum(p['match'] for p in pairs)}/{len(pairs)} 局。"]
    text+=['','[逐局详情和触发次数](comparison.json) · [配置](config.json)']
    (path/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    review(p.parse_args().folder)
