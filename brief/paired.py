"""Summarize actual decisions. A recorded model query need not imply an intervention."""
import json,csv,numpy as np
from pathlib import Path
from collections import Counter
root=Path('route3/paired18')
def read(f):return json.loads(f.read_text(encoding='utf8'))
by={}
raw=[]
for seed in read(root/'config.json')['pilot']:
    by[seed]={}
    for arm in ('rules','bc','dapg'):
        p=(Path('route3/sprint18') if arm=='rules' else root/arm)/str(seed)
        if not (p/'result.json').exists():continue
        r=read(p/'result.json')
        a=r.get('paired_observations',[])
        if a:
            with np.load(p/'exact_inputs.npz') as z:
                assert len(a)==len(z['vec'])==len(z['pov'])==len(z['mask'])
        tr={q['tick']:q for q in map(json.loads,(p/'trace.jsonl').open(encoding='utf8')) if 'allowed' in (q.get('detail') or {})}
        n=r['night'];changes=0;diff=0
        for x in a:
            y=tr[x['tick']];de=y['detail']
            assert set(x['legal'])==set(de['allowed'])
            assert y['macro']==x[arm]
            changes+=x[arm]!=de['rule']
            diff+=x['bc']!=x['dapg']
            raw.append([seed,arm,x['tick'],de.get('depth'),de['rule'],x['bc'],x['dapg'],y['macro']])
        by[seed][arm]=dict(start=n['start'],cap=n['confirmed'],elapsed=n['confirmed']-n['start'] if n['confirmed']!=None else None,stay=n['stay400'],life=r['ticks'],ok=r['reached_day'],changed=changes,diff=diff,queries=len(a),placement=len(n['placements']),pose=r['spawn'],entry=r['night_entry'])
with (root/'同帧选择.csv').open('w',encoding='utf-8-sig',newline='') as out:
    w=csv.writer(out);w.writerow(['地图','执行组','刻','坑深','规则','BC','DAPG','执行动作']);w.writerows(raw)
rows=['# 新版策略的决策对照','','每个模型在同一帧、同一向量、同一合法集合上各预测一次，只有执行组影响游戏。规则复用 sprint18。三图按故障类型挑选，不能代表全部地图。未复现完全相同的白天过程时，不直接归因整日差异。','','|地图|组别|庇护开始|封顶耗时|留守400刻|存活时长|整日|模型选项数大于一的决策|改选规则|两模型分歧|','|---|---|---:|---:|---|---:|---|---:|---:|---:|']
for seed in by:
    for arm,v in by[seed].items():
        rows.append('|'+ '|'.join(str(x) for x in [seed,arm,v['start'],v['elapsed'] if v['elapsed']!=None else '未确认','是' if v['stay']!=None else '否',v['life'],'是' if v['ok'] else '否',*([v['queries'],v['changed'],v['diff']] if arm!='rules' else ['·']*3)])+'|')
rows+=['','[逐决策记录](同帧选择.csv) · [出生位置核查](REPORT.md)','','在 23 号第 2248 刻，规则在两格深时继续挖，BC 和 DAPG 选择封顶。两者放置都超时。第 2281 刻两模型分歧，BC 选下挖，DAPG 再尝试一次封顶。规则用 128 刻封顶，BC 用 181 刻，DAPG 用 180 刻。']
(root/'决策对照.md').write_text(chr(10).join(rows),encoding='utf8')
Path('brief/pairs.json').write_text(json.dumps(by))
print('\n'.join(rows[6:-4]))
