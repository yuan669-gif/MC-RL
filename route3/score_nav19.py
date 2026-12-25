"""Paired analysis. Report pre-intervention drift, including when gates agree."""
from pathlib import Path
import json,math
root=Path(__file__).resolve().parent/'paired_nav19'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def trace(d):
    with (d/'trace.jsonl').open() as f:return {q['tick']:q for q in map(json.loads,f)}
def delta(a,b):
    return math.dist([a['state'][k] for k in 'xyz'],[b['state'][k] for k in 'xyz'])
def score():
    rows=['# 同出生点的纯探索对照','','四张未拟合地图，每张只跑探索，最多 800 刻。两组保留同样的防跌落、停滞门槛和绕行候选。位移组按过去 24 刻是否沿当前朝向走出一格决定，联合组从历史位移和画面估计接下来是否能前进。每张图先自然生成一局，另一组复用出生姿态，交替先后顺序。此项移除了采木竞争，不能作为课程成绩。','','|地图|先运行|位移组半径|联合组半径|位移组达标刻|联合组达标刻|首个模型判断刻|此前最大位置差|首次不同动作刻|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    totals=[[],[]]
    detail={}
    for s in read(root/'config.json')['seeds']:
        paths=[root/k/str(s) for k in ('history','joint')]
        a,b=[read(d/'result.json') for d in paths]
        assert a['spawn']==b['spawn']
        u,v=map(trace,paths)
        both=sorted(set(u)&set(v))
        end=min([e[0] for q in [a,b] for e in q['progress_policy']]+[800])
        drift=max([delta(u[i],v[i]) for i in both if i<end] or [0])
        change=next((i for i in both if u[i]['macro']!=v[i]['macro'] or u[i]['detail'].get('turn_delta')!=v[i]['detail'].get('turn_delta')),None)
        detail[s]=[z['progress_policy'] for z in [a,b]]
        time=[z['marks']['explore'].get('dist32','无') for z in [a,b]]
        for i,z in enumerate([a,b]):totals[i].append([z['radius1600'],time[i]!='无',z['final']['life']])
        rows.append(f"|{s}|{'位移' if s%2 else '联合'}|{a['radius1600']:.2f}|{b['radius1600']:.2f}|{time[0]}|{time[1]}|{end if end<800 else '无'}|{drift:.2f}|{change if change is not None else '无'}|")
    rows+=['','首个模型判断刻取两组中最早的一次。动作差异只比较共同有日志的刻，检查宏动作名与转向角。位置差使用三维欧氏距离。若决策前已经有偏差，不能把后续差距全归给预测模型。','']
    for title,vals in zip(('位移','联合'),totals):
        rows.append(f"- {title}组达到 32 格共 {sum(x[1] for x in vals)}/4，平均最大半径 {sum(x[0] for x in vals)/4:.2f}，结束时最低生命 {min(x[2] for x in vals):.1f}。")
    (root/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
    (root/'interventions.json').write_text(json.dumps(detail,indent=2))
    print(chr(10).join(rows[6:]))
if __name__=='__main__':score()

