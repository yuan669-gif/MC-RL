"""Summarize only completed cold starts. Never infer tool use from crafting."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SEEDS = (83,149,307,503,11,47,211,401,607)


def peak(r):
    return max([r['peak_logs_by_2400'], r['final']['log']] +
               [int(e['logs']) for e in r['transitions'] if 'logs' in e])


def report(folder,final=False):
    rows=[]
    for seed in SEEDS:
        path=folder/str(seed)/'result.json'
        if not path.exists():
            continue
        old=json.loads((ROOT/'wood01'/str(seed)/'result.json').read_text())
        r=json.loads(path.read_text())
        m=r['mining']
        assert r['seed']==seed and r['log_target']==3 and r['limits']==old['limits']
        assert r['trunk_sha']==old['trunk_sha'] and m['weights']==old['mining']['weights']
        rows.append(dict(seed=seed,before=int(peak(old)),after=int(peak(r)),
                         old2400=old['peak_logs_by_2400'],now2400=r['peak_logs_by_2400'],
                         explore=r['marks']['explore'].get('dist32'),third=r['third_tick'],
                         picks=m['peak_picks'],mined=m['start'] is not None,
                         losses=m['losses'],reserve=m['reserve_attack_ticks'],
                         coal=m['times'].get('coal'),stop=m['stop']))
    if final:
        assert len(rows)==len(SEEDS)
    target=3
    lines=['# 九图采木与木镐复测','',
           '自然出生、空背包、冻结权重。箭头左侧为 wood01 弹性四木，右侧为三木一镐。','',
           '|地图|2400 刻木数|转合成前木数|三木刻|探索达标刻|木镐峰值|进入采矿|损坏数|备用镐挥击刻数|获煤刻|结束原因|',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('|[{seed}]({seed}/result.json)|{old2400} → {now2400}|{before} → {after}|{third}|{explore}|{picks}|{mine}|{broken}|{reserve}|{coal}|{stop}|'.format(
            **r,mine='是' if r['mined'] else '否',broken=len(r['losses'])).replace('None','—'))
    lines.append('')
    for label,group in [('原失败组',rows[:4]),('回归组',rows[4:]),('全部',rows)]:
        if not group:continue
        counts=[sum(r[k]>=3 for r in group) for k in ('before','after','old2400','now2400')]
        lines.append(f"- {label}共 {len(group)} 局，三木达成 {counts[0]} → {counts[1]}，2400 刻内达成 {counts[2]} → {counts[3]}。")
    (folder/'comparison.json').write_text(json.dumps(dict(rows=rows,final=final,target=target),indent=2))
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('WOOD_REPORT',len(rows),target,flush=True)
