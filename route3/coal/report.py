"""Read completed runs and render a local, offline survey with measured outcomes."""
from pathlib import Path
from html import escape
import json
from plan import HERE, openings

def read(file):
    return json.loads(file.read_text(encoding='utf8'))

def status(r):
    if not r:return '待验证'
    m=r['marks']['torch']
    route=r['route']
    if 'coal' in m:
        return ('已放火把' if 'light' in m else '煤已入包') + (' · 回退' if route.get('fallback') else '')
    if r['mining']['start'] is None:
        return '未进入采矿' if r['final']['life']>0 else '采矿前死亡'
    if 'returned' not in route:return '未回到出生区'
    if 'drill' not in route:return '未到下挖点'
    return '已下挖，未获煤'

def diagram(seed,rec,r):
    x,_,z=rec['center']
    def pt(a,b):return f'{160+8*(a-x):g},{160+8*(b-z):g}'
    svg=['<svg viewBox="0 0 320 320" aria-label="出生区和三个候选点">']
    for i in range(0,321,32):
        svg.append(f'<path d="M{i} 0V320 M0 {i}H320" stroke="#dfe7ea"/>')
    svg.append('<path d="M160 0V320 M0 160H320" stroke="#afc1c8"/>')
    if r:
        coords=' '.join(pt(*p) for p in r['last_path'])
        svg.append(f'<polyline points="{coords}" fill="none" stroke="#3268bf" stroke-width="2.4"/>')
    for a,_,b in openings(int(seed)):
        svg.append(f'<circle transform="translate({pt(a,b)})" r="3.3" fill="#21856a" opacity=".6"/>')
    for no,p in reversed(list(enumerate(rec['options'],1))):
        c='#d66718' if no==1 else '#647789'
        svg.append(f'<g transform="translate({pt(p["x"],p["z"])})"><circle r="9" fill="{c}"/>'
                   f'<text y="4" fill="white" text-anchor="middle" font-size="12">{no}</text></g>')
    if r and 'entry' in r['route']:
        a,_,b=r['route']['entry']
        svg.append(f'<circle transform="translate({pt(a,b)})" r="12" fill="none" stroke="#3268bf" stroke-width="2"/>')
    svg.append('<text x="12" y="18" font-size="12">北 ↑</text><text x="280" y="310" font-size="12">东 →</text></svg>')
    return ''.join(svg)

def main():
    cards=[]
    results={}
    site_checks={}
    recommended=[]
    survey=read(HERE/'survey.json')
    for seed,rec in survey.items():
        if not rec['options']:continue
        path=HERE/('probe01' if seed=='11' else 'probe02')/seed
        r=read(path/'result.json') if (path/'result.json').exists() else None
        detail=''
        if r:
            route=r['route']
            times=r['marks']['torch']
            pts=[]
            with (path/'trace.jsonl').open(encoding='utf8') as f:
                for row in map(json.loads,f):
                    if row['phase']=='mine' and row['macro'] in ('return_home','to_site','coal_drill'):
                        pts.append([round(row['state'][k],2) for k in 'xz'])
            r['last_path']=pts
            detail=' · '.join(f'{title} {tick}' for title,tick in (
                ('木镐',times.get('pickaxe')),('返程到达',route.get('returned')),
                ('下挖',route.get('drill')),('获煤',times.get('coal')),
                ('合成',times.get('torch')),('放置',times.get('light'))) if tick is not None)
            if not detail:detail='未合成木镐'
            results[seed]=dict(outcome=status(r),route=route,marks=times,stop=r['mining']['stop'],
                               end=r['ticks'],life=r['final']['life'])
        extra=[]
        verified=None
        for group in ('probe01','probe02','sites02','sites03','recheck01'):
            f=HERE/group/seed/'result.json'
            if not f.exists():continue
            check=read(f)
            supplied=bool(check.get('fixture'))
            assert supplied == group.startswith('sites')
            times=check['mining']['times']
            site=check['route'].get('site')
            if 'coal' in times and site and not check['route'].get('fallback'):
                verified=next(i for i,opt in enumerate(rec['options'],1)
                              if [opt['x'],opt['z'],opt['y']]==site)
            site_checks.setdefault(seed,[]).append(dict(group=group,fixture=supplied,
                site=site,times=times,stop=check['mining']['stop'],end=check['ticks'],
                coal_verified=bool('coal' in times and site and not check['route'].get('fallback'))))
            if group.startswith('probe'):continue
            label='预置工具' if supplied else '空背包复测'
            summary='未获煤' if 'coal' not in times else f"第 {times['coal']} 刻获煤"
            if 'placed' in times:summary+='，已放火把'
            extra.append(f'<div>{label}　{summary}</div>')
        order=list(enumerate(rec['options'],1))
        order.sort(key=lambda pair:pair[0]!=verified)
        recommended.append(dict(home=[x for x in rec['center'][::2]],
                                targets=[[o['x'],o['z'],o['y']] for _,o in order]))
        rows=''
        for idx,q in enumerate(rec['options'],1):
            rows+=f"""<tr><td>{idx}{' ✓' if idx==verified else ''}</td><td>{q['dx']:+g}, {q['dz']:+g}</td>
            <td>{q['x']:g}, {q['z']:g}</td><td>{q['y']}</td><td>{q['depth']}</td></tr>"""
        x,_,z=rec['center']
        cards.append(f"""<article><header><b>种子 {seed}</b><strong>{escape(status(r))}</strong></header>
        <p>出生中位 X/Z　{x:g}, {z:g}　·　{rec['n']} 局</p>
        {diagram(seed,rec,r)}
        <table><thead><tr><th>点</th><th>ΔX, ΔZ</th><th>脚下 X, Z</th><th>煤 Y</th><th>深度</th></tr></thead>
        <tbody>{rows}</tbody></table><footer>首轮　{detail}{''.join(extra)}</footer></article>""")
    count=lambda key:sum(key in row['marks'] for row in results.values())
    page=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>出生区采煤调查</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#edf2f4;color:#132e3f;font:15px/1.6 system-ui,sans-serif}}
    main{{margin:auto;max-width:1280px;padding:24px}}h1{{margin-bottom:6px}}h2{{font-size:17px;color:#17644f}}
    section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:16px}}
    article{{border:1px solid #cfdbdf;border-radius:12px;padding:15px;background:white;break-inside:avoid}}
    header{{display:flex;justify-content:space-between;align-items:center}}b{{font-size:20px}}strong{{color:#186b53}}
    svg{{width:100%;background:#f6f9fa;border-radius:6px}}table{{font-size:13px;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}}
    td,th{{border-bottom:1px solid #dbe4e7;padding:5px 1px;text-align:left}}tbody tr:first-child{{color:#a24709;font-weight:700}}
    article p,footer{{font-size:13px;color:#47616d}}footer{{padding-top:12px}}
    </style><main><h1>出生区采煤调查</h1>
    <h2>首轮空背包 {len(results)} 局　合成木镐 {count('pickaxe')} 局　煤入包 {count('coal')} 局　放置火把 {count('light')} 局</h2>
    <p>✓ 代表该点已有煤入包证据。补测从自然出生点自带一把木镐、一根木棍，仅验证寻矿和采集。个别空背包复测单列。图中蓝线仅展示首轮。</p>
    <p>绿色为历史出生点，橙色为首选，灰色为备选，蓝线为本轮返程与定位轨迹，蓝圈为实际下挖位置。每个网格边长 4 格。X 向东增加，Z 向南增加。</p>
    <p>候选点来自离线 1.11.2 地形估算，Δ 相对出生中位坐标。以本局实际 X/Z 导航，从当地地面计算深度。下方事件时间单位为游戏刻。23 号未纳入。本轮为固定地图专项诊断，不能据此推断陌生地图表现。</p>
    <section>{''.join(cards)}</section></main></html>"""
    (HERE/'index.html').write_text(page,encoding='utf8')
    (HERE/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (HERE/'site_checks.json').write_text(json.dumps(site_checks,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (HERE/'recommended.json').write_text(json.dumps(recommended,indent=2)+'\n',encoding='utf8')
    for seed,row in results.items(): print(seed,row['outcome'],row['marks'],row['route'].get('fallback'))
if __name__=='__main__':main()
