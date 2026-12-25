"""Report the archived spawn-pose subset separately from cold starts."""
from pathlib import Path
import argparse
import json
import math

ROOT=Path(__file__).resolve().parent


def metrics(folder):
    r=json.loads((folder/'result.json').read_text())
    with (folder/'trace.jsonl').open() as stream:
        a=[b for b in map(json.loads,stream) if b['phase'] in ('explore','wood')]
    pose=tuple(a[0]['state'][k] for k in ('x','y','z','yaw','pitch'))
    last=next((e['end'] for e in r['transitions'] if e['phase']=='wood'),r['ticks'])
    hp=[b['state']['life'] for b in a]+([r['final']['life']] if r['ticks']==last else [])
    height=[b['state']['y'] for b in a]
    return dict(start=pose,first=r['times'].get('log1'),third=r['third_tick'],
                peak=max([r['peak_logs_by_2400']]+[e['logs'] for e in r['transitions']
                          if e['phase'] in ('explore','wood') and 'logs' in e]+[r['final']['log']]),
                hp=min(hp),end=last,lowest=min(height),explore=r['marks']['explore'].get('dist32'),
                scans=len(r.get('footing',{}).get('scans',[])),impacts=r.get('footing',{}).get('impacts',[]))


def report(folder):
    pairs=[]
    lines=['# 同起点采木复测','','两版均使用标准观测和冻结权重。左侧为 wood01，右侧复用对应初始位置和视角，三木或采木截止即停。地图生成和后续动作仍可能有差异。空白里程碑记为 —。','',
           '|地图|木数|首木刻|三木刻|最低记录生命|探测次数|新探索达标刻|',
           '|---|---|---|---|---|---|---|']
    for file in sorted(folder.glob('*/result.json'),key=lambda p:int(p.parent.name)):
        seed=file.parent.name
        old=metrics(ROOT/'wood01'/seed)
        new=metrics(file.parent)
        if math.dist(old['start'],new['start'])>.02:raise ValueError((seed,old['start'],new['start']))
        pairs.append(dict(seed=seed,old=old,new=new))
        def pair(key):
            return ' → '.join(str(item[key]) if item[key]!=None else '—' for item in (old,new))
        lines.append(f"|[{seed}]({seed}/result.json)|{pair('peak')}|{pair('first')}|{pair('third')}|"
                     f"{pair('hp')}|{new['scans']}|{new['explore'] or '—'}|")
    for k in ('old','new'):
        p=[pair[k] for pair in pairs]
        lines.append(f"\n{'原版' if k=='old' else '复测'}共 {len(p)} 局，首木 {sum(bool(x['first']) for x in p)} 局，"
                     f"2400 刻内三木 {sum(x['third'] is not None and x['third']<=2400 for x in p)} 局，"
                     f"截止前三木 {sum(bool(x['third']) for x in p)} 局。")
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (folder/'comparison.json').write_text(json.dumps(pairs,indent=2))
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    arg=p.parse_args().folder
    assert arg.isalnum() and arg.startswith('paired')
    report(ROOT/arg)
