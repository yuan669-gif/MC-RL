"""Reconcile saved joint rollouts with the course scoring code, offline."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'upstream'))
from survive_day import EVAL_SEEDS, summarize
from mc_rl.tasks import get_task

SEEDS = tuple(s for s in EVAL_SEEDS if s != 23)
NAMES = dict(explore='探索', wood='采木', craft='工作台', tools='木制工具',
             hunt='狩猎', eat='进食', shelter='挖坑封顶', nightfall='进入夜晚',
             survive_day='生存一天', torch='煤炭火把')
EVENTS = dict(log1='首木', log3='同时持有三木', cumulative3='累计三木', placed='放工作台', sword='木剑', pickaxe='木镐',
              meat='肉入包', ate='吃肉', mine='进入采矿', cobblestone='圆石', coal='煤炭',
              torch='合成火把', light='放置火把', roof='确认封顶', stay='封顶连续待满400刻')


def score(r, folder):
    assert r['episode']['survival_steps'] == r['ticks'] and r['done']
    assert r['log_target'] == 3 and r['dapg'] and r['night']['mode'] == 'dapg'
    points, success = {}, {}
    for key in NAMES:
        task, marks = get_task(key), r['marks'][key]
        assert set(marks) <= {m.key for m in task.milestones}
        for m in task.milestones:
            if m.key in marks:
                assert 0 <= marks[m.key] <= min(task.horizon, r['ticks'])
                assert all(marks[pre] <= marks[m.key] for pre in m.requires)
        points[key] = int(sum(m.points for m in task.milestones if m.key in marks))
        success[key] = task.success_key in marks
        assert r['skills'][key] == dict(score=points[key], success=success[key],
                                         goal=task.success_key, horizon=task.horizon)
    mine, night, foot = r['mining'], r['night'], r['footing']
    times = {k: r['times'].get(k) for k in EVENTS}
    times['cumulative3'] = min((x for x in [times['log3'],r['marks']['nightfall'].get('log3')]
                                if x is not None),default=None)
    times.update(mine=mine['start'], roof=night['confirmed'], stay=night['stay400'])
    # The mining controller stops recording inventory at the night handoff.
    # Digging the shelter can still yield e.g. the first cobblestone.
    for key,mark,local in [('cobblestone','cobble','cobblestone'),('coal','coal','coal'),
                           ('torch','torch','torch'),('light','light','placed')]:
        candidates = (mine['times'].get(local), r['marks']['torch'].get(mark))
        times[key] = min((t for t in candidates if t is not None), default=None)
    pairs=Counter()
    actions=Counter()
    raw=Counter()
    mixed=Counter()
    minfood=20
    with (folder/str(r['seed'])/'trace.jsonl').open(encoding='utf8') as f:
        for line in f:
            step=json.loads(line)
            info=step['detail']
            if step['phase']=='night' and 'dapg' in info:
                pairs[info['rule']+' -> '+info['dapg']]+=1
                chosen=info.get('combined',info['dapg'])
                assert chosen==step['macro'] and chosen in info['allowed']
                raw[info['dapg']]+=1
                actions[chosen]+=1
                if 'combined' in info:
                    mixed[info['dapg']+' / '+info.get('bc','—')+' → '+chosen]+=1
            if times['meat'] is not None and step['tick']>=times['meat']:
                minfood=min(minfood,step['state']['food'])
    assert raw==Counter(night['dapg_actions']) and actions==Counter(night['policy_actions'])
    return dict(**r['episode'], scores=points, success=success, times=times,
                mixed=mixed,chosen=actions,refuge=r.get('refuge',{}),
                entry=night['start'],marks=r['marks']['shelter'],
                decisions=pairs, sampled_food=minfood if times['meat'] is not None else None,
                rule_seal=night['rule_actions'].get('seal_above',0),
                dist32=r['marks']['explore'].get('dist32'), stop=mine['stop'],
                sunset=r['marks']['nightfall'].get('shelter'),
                walk=foot['counts'].get('supported_walk',0), pace=foot['pace'],
                impacts=foot['impacts'], dapg=night['dapg_actions'],
                waypoint=r.get('route',{}).get('target'), drill=r.get('route',{}).get('drill'),
                five=r['marks']['wood'].get('log5'))


def table(lines, head, rows):
    lines.extend(['| '+' | '.join(map(str,head))+' |', '|'+ '---|'*len(head)])
    for row in rows:
        lines.append('| '+' | '.join('—' if x is None else str(x) for x in row)+' |')
    lines.append('')


def report(folder,expected=None):
    expected=expected or (SEEDS if folder.name=='full01' else
                 tuple(s for s in EVAL_SEEDS if (folder/str(s)/'result.json').is_file()))
    records = [json.loads(f.read_text(encoding='utf8')) for s in expected
               for f in [folder/str(s)/'result.json'] if f.is_file()]
    if not records:
        print('No completed maps')
        return
    rows = [score(r,folder) for r in records]
    n = len(rows)
    assert len({r['seed'] for r in rows}) == n
    assert len({r['night']['weight_sha'] for r in records}) == 1
    assert len({str(r['mining']['weights']) for r in records}) == 1
    assert len({'route' in r for r in records})==1
    assert len({r['night'].get('adaptive',False) for r in records})==1
    general='route' not in records[0]
    official = summarize([r['episode'] for r in records])
    skills = {k: dict(success=sum(r['success'][k] for r in rows),
                      mean=mean(r['scores'][k] for r in rows),
                      full=sum(r['scores'][k]==100 for r in rows)) for k in NAMES}
    totals = {k:sum(r['times'][k] is not None for r in rows) for k in EVENTS}
    pace = Counter()
    for r in rows:
        pace.update(r['pace'])
    def rate(x):
        return f'{x}/{n} ({100*x/n:.1f}%)'
    def speed(k):
        return pace[k+'_blocks']/max(1,pace[k+'_ticks'])
    def seeds(check):
        return '、'.join(str(r['seed']) for r in rows if check(r)) or '无'
    lines = [f'# 三木整日联合测试 · 已完成 {n}/{len(expected)} 图', '',
        '自然出生，空背包，冻结权重，128×128 标准观测，逐刻行动，奖励屏蔽。'
        + ('使用通用控制器，无离线矿点。' if general else
           '采矿使用按出生坐标匹配的离线矿点，结果仅适用于本轮固定地图诊断。'),'',
        f"按课程 summarize 统计，存活中位数为 {official['median_survival_steps']:g} 刻，"
        f"整日达成 {rate(official['completed_day_count'])}。门槛为存活至 {official['completion_threshold']} 刻。",
        '', '## 十项核心任务', '',
        '限时从出生算起。按上游任务表核对得分、前置条件与成功标志。'
        '各项满分 100，三木成功得 75 分，五木才满分。进入夜晚按存活至 16000 刻判成功。'
        '任务内分数不直接折算作业总评。','']
    table(lines,['任务','时限','成功条件','成功率','均分','满分局数'],
          ((title,get_task(k).horizon,get_task(k).success_key,rate(v['success']),f"{v['mean']:.1f}",v['full'])
           for k,title in NAMES.items() for v in [skills[k]]))
    table(lines,['地图','存活刻','生命','饱食',*NAMES.values()],
          ((f"[{r['seed']}]({r['seed']}/result.json)",r['survival_steps'],r['life'],r['food'],
            *r['scores'].values()) for r in rows))
    lines.extend(['## 整局实际动作', '', '下表记录首次触发刻数，横线表示没有确认。'
        '封顶确认需要消耗方块、下挖至少两格且看不到天空。独立挖坑封顶任务只统计前 2400 刻。',''])
    for keys in (list(EVENTS)[:8],list(EVENTS)[8:]):
        table(lines, ['地图']+[EVENTS[k] for k in keys],
              [[r['seed']]+[r['times'][k] for k in keys] for r in rows]+
              [['完成']+[str(totals[k])+'/'+str(n) for k in keys]])
    lines.extend([f"日落前封顶里程碑达成 {rate(sum(r['sunset'] is not None for r in rows))}。"
        + ('' if general else f"实际开始按矿点下挖的地图为 {seeds(lambda r:r['drill'] is not None)}。"),
        '', '## 移动与安全', '',
        f"连续直行样本中，普通步行 {pace['walk_ticks']} 刻，均速 {speed('walk'):.3f} 格/刻。"
        f"潜行 {pace['creep_ticks']} 刻，均速 {speed('creep'):.3f} 格/刻。"
        '只统计可连续观测的稳定直行片段。两种动作所处位置不同，不能归因到整局提速比例。',''])
    table(lines,['地图','32格达成刻（限时内）','放行步数','疑似跌伤记录（刻、落差、掉血）','转入庇护的原因','庇护模型决策数'],
          ((r['seed'],r['dist32'],r['walk'],r['impacts'] or None,r['stop'],sum(r['dapg'].values())) for r in rows))
    if records[0]['night'].get('adaptive'):
        lines += ['## 庇护交接', '',
                  '各列为自出生以来的游戏刻。首次下挖时的位置作为课程竖井起点。独立庇护任务以第 2400 刻内封顶为成功。满分还需要下挖三格并在时限内封顶后待满 400 刻。日落前封顶的截止时间是第 12600 刻。','']
        table(lines,['地图','开始选址','转庇护','下挖一格','下挖两格','下挖三格','限时封顶','限时停留','日落前封顶'],
              ((r['seed'],r['refuge'].get('search_start'),r['entry'],
                *(r['marks'].get(k) for k in ('dig1','dig2','dig3','sealed','stay')),r['sunset']) for r in rows))
        table(lines,['地图','原始 DAPG / BC → 融合选择（次数）'],
              ((r['seed'],'，'.join(f'{k} ({v})' for k,v in r['mixed'].items()) or None) for r in rows))
    lines += ['## 冻结 DAPG 的动作选择', '',
              '逐条对照庇护阶段的规则首选与 DAPG 原始输出。只有多个候选时模型才决策。'
              '封顶指令次数不代表放置成功。此对照无法估计换用纯规则后的胜率。', '']
    table(lines,['地图','规则首选 → 原始 DAPG（次数）','规则指定封顶次数','确认封顶刻','拿肉后采样最低饱食度'],
          ((r['seed'],'，'.join(f'{k} ({v})' for k,v in r['decisions'].items()) or None,
            r['rule_seal'],r['times']['roof'],r['sampled_food']) for r in rows))
    if (folder/'503_interrupted').exists():
        if n==len(SEEDS) and folder.name=='full01':
            lines += ['## 关键回放核对', '',
                '- 211 号在第 3160 刻拿齐三木，超过 2400 刻采木期限。401 号用两木进入合成，做出木剑后才在第 3299 刻捡到第三木，没有回去补木镐。503 号只有一木。',
                '- 11、47、607 号有肉入包，之后采样记录里的饱食度最低仍为 20。不能据此评价饥饿时的进食能力。',
                '- 47、83 号在预设矿点下挖后均做出并放置火把。307 号在第 11000 刻切到庇护阶段，第 11064 刻才拿到煤，仍有一根木棍，未回到合成流程。',
                '- 607 号第 6616 刻首次下挖，封顶时横向偏移 1.509 格，超过课程 in_shaft 的 1.5 格。控制器重选过井口，课程计分仍以首次下挖为准。',
                '- 401 号成功封顶的那次动作由模型在多个选项中选出。其余七次成功封顶由规则限定为单一动作。11 号未确认封顶，模型在规则首选封顶时选了 628 次潜行。',
                '- 149 号本轮出生高度为 71，未复现之前的高树冠开局。狩猎期间记录过一次约 3.6 格的下降与 1 点掉血，本局未触发快速步行。','']
        lines += ['## 运行记录', '',
                  '首轮 503 号触发落地制动，因尚无转向目标，日志读取朝向时报错。'
                  '已保存[中断轨迹](503_interrupted/trace.jsonl)。修复制动时读取朝向的问题后，从自然出生重跑 503，再跑 607。'
                  '中断局未纳入分母。前七图结果保留，权重未更换。','',
                  '[首轮日志](../../../logs/joint_full_speed01.log) · [首轮进度](../../../logs/joint_full_speed01.status.log)'
                  ' · [续跑日志](../../../logs/joint_full_speed01_resume.log) · [续跑进度](../../../logs/joint_full_speed01_resume.status.log)','']
    lines += ['[课程评分说明](../../../upstream/Homework2-Minecraft.md) · [任务定义](../../../upstream/mc_rl/tasks.py)'
              ' · [生存统计](../../../upstream/survive_day/scoring.py) · [汇总数据](summary.json)']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    summary = dict(official=official,skills=skills,counts=totals,pace=pace,rows=rows)
    (folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding='utf8')
    with (folder/'scores.csv').open('w', encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','ticks','life','food',*NAMES,*('ok_'+k for k in NAMES),*('tick_'+k for k in EVENTS)])
        for r in rows:
            w.writerow([r['seed'],r['survival_steps'],r['life'],r['food'],*r['scores'].values(),
                        *r['success'].values(),*r['times'].values()])
    print(n,official['completed_day_count'],totals)
    for r in rows:
        print(r['seed'],r['survival_steps'],r['life'],r['walk'],r['stop'],r['impacts'],list(r['scores'].values()))


if __name__ == '__main__':
    report(HERE/(sys.argv[1] if len(sys.argv)>1 else 'full01'),tuple(map(int,sys.argv[2:])))
