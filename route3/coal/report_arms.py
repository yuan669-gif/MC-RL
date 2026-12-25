"""Offline, seed-matched shelter comparison. Run with a path to the three arm directories."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

if __package__:
    from .full_report import EVENTS, NAMES, EVAL_SEEDS, get_task, summarize, table
else:
    from full_report import EVENTS, NAMES, EVAL_SEEDS, get_task, summarize, table
from survive_day.scoring import completed_day
from survive_day.constants import DAY_COMPLETION_STEPS, MAX_EPISODE_STEPS


ARMS = dict(rules='规则', bc='BC', dapg='DAPG')
TASKS = {key: get_task(key) for key in NAMES}
EVENTS = dict(EVENTS, entry='转入庇护', sunset='日落前封顶里程碑')
POSE = ('x', 'y', 'z', 'yaw', 'pitch')


def check(valid, message):
    if not valid:
        raise ValueError(message)


def course_scores(result):
    scores, success = {}, {}
    for key, task in TASKS.items():
        marks = result['marks'][key]
        check(set(marks) <= {m.key for m in task.milestones}, f'{key} 未知里程碑')
        for m in task.milestones:
            if m.key in marks:
                tick = marks[m.key]
                check(0 <= tick <= min(task.horizon, result['ticks'])
                      and all(p in marks and marks[p] <= tick for p in m.requires),
                      f'{key}.{m.key} 超时或缺少前置条件')
        scores[key] = sum(m.points for m in task.milestones if m.key in marks)
        success[key] = task.success_key in marks
        expected = dict(score=scores[key], success=success[key], goal=task.success_key, horizon=task.horizon)
        check(expected == result['skills'][key], f'{key} 与课程得分表不符')
    return scores, success


def timeline(result):
    mine, night = result['mining'], result['night']
    marks = result['marks']
    times = {k: result['times'].get(k) for k in EVENTS}

    def first(*candidates):
        return min((n for n in candidates if n is not None), default=None)

    times.update(mine=mine['start'], entry=night['start'], roof=night['confirmed'], stay=night['stay400'],
                 sunset=marks['nightfall'].get('shelter'),
                 cumulative3=first(times['log3'], marks['nightfall'].get('log3')))
    for k, mark, local in (('cobblestone', 'cobble', 'cobblestone'), ('coal', 'coal', 'coal'),
                           ('torch', 'torch', 'torch'), ('light', 'light', 'placed')):
        times[k] = first(mine['times'].get(local), marks['torch'].get(mark),
                         night.get('lighting', {}).get(local))
    check(times['sunset'] is None or times['sunset'] <= 12600, '日落前封顶记录超时')
    return times


def trace(path, arm, night):
    # A single decision can generate many physical ticks. Only the first
    # tick carries the legal candidate list. Placement retries are separate.
    pose, decisions, forced = None, [], Counter()
    last = -1
    with path.open(encoding='utf8') as stream:
        for line in stream:
            step = json.loads(line)
            tick, info = step['tick'], step['detail']
            check(tick > last, '动作记录时间不递增')
            last = tick
            if tick == 0:
                state = step['state']
                pose = [state[k] for k in POSE]
                check(not any(state[k] for k in ('log', 'planks', 'wooden_pickaxe', 'wooden_sword',
                                                  'crafting_table', 'stick', 'dirt', 'cobblestone',
                                                  'meat', 'coal', 'torch')), '出生时已携带物资')
            if step['phase'] != 'night':
                continue
            check('combined' not in info and not info.get('prior_used'), f'{tick} 混入融合动作')
            if 'allowed' not in info:
                continue
            allowed, rule, action = info['allowed'], info['rule'], step['macro']
            check(allowed and rule == allowed[0] and action in allowed, f'{tick} 候选动作不符')
            model = arm != 'rules' and len(allowed) > 1
            keys = {'bc', 'dapg'}.intersection(info)
            if model:
                check(keys == {arm} and info[arm] == action, f'{tick} 模型动作与执行记录不符')
                decisions.append(dict(tick=tick, rule=rule, action=action, changed=rule != action,
                                      allowed=allowed, depth=info.get('depth')))
            else:
                check(not keys and action == rule, f'{tick} 规则选择不符')
                forced[action] += 1
    check(last >= 0, '动作记录为空')
    counts = Counter(d['action'] for d in decisions)
    for k in ('raw_actions', 'policy_actions'):
        check(counts == Counter(night[k]), f'{k} 调用次数不符')
    check(forced == Counter(night['rule_actions']), '规则动作计数不符')
    check(Counter(night['dapg_actions']) == (counts if arm == 'dapg' else Counter()),
          'DAPG 动作计数不符')
    return pose, decisions


def score(result, path, arm, seed):
    ep, night = result['episode'], result['night']
    check(ep['seed'] == result['seed'] == seed and ep['survival_steps'] == result['ticks']
          and 0 < result['ticks'] <= MAX_EPISODE_STEPS, '种子或存活刻数不符')
    check(result['arm'] == night['mode'] == arm and result['dapg'] == (arm == 'dapg')
          and night['adaptive'] is True, '策略组不符')
    check(result['log_target'] == 3 and 'route' not in result and 'fixture' not in result,
          '须为三木、自然出生、无离线矿点')
    check(not night.get('cases_sha') and not night.get('bc_sha') and not night.get('fusion'),
          '不能混入案例或 BC 融合')
    check(bool(night['weight_sha']) == (arm != 'rules'), '庇护模型权重记录不符')
    check(result['version_sha'], '缺少统一源码版本')
    scores, success = course_scores(result)
    pose, decisions = trace(path / 'trace.jsonl', arm, night)
    if pose is None:
        pose=result.get('spawn')
    elif result.get('spawn') is not None:
        check(pose==result['spawn'], '出生位姿与首帧不符')
    times = timeline(result)
    latency = None
    if times['entry'] is not None and times['roof'] is not None:
        latency = times['roof'] - times['entry']
    return dict(arm=arm, seed=seed, episode=ep, completed_day=completed_day(ep), spawn=pose,
                scores=scores, success=success, times=times, latency=latency, decisions=decisions,
                changed=sum(d['changed'] for d in decisions), stop=result['mining']['stop'],
                impacts=result['footing']['impacts'], damage=result.get('damage',[]),
                version_sha=result['version_sha'], weight_sha=night['weight_sha'],
                trunk_sha=result['trunk_sha'], mining_sha=result['mining']['weights'])


def aggregate(rows):
    n = len(rows)
    delays = [r['latency'] for r in rows if r['latency'] is not None]
    changes = Counter(f"{d['rule']} → {d['action']}" for r in rows
                      for d in r['decisions'] if d['changed'])
    return dict(n=n, missing=[s for s in EVAL_SEEDS if s not in {r['seed'] for r in rows}],
                official=summarize([r['episode'] for r in rows]) if n else None,
                skills={k: dict(success=sum(r['success'][k] for r in rows),
                                mean=mean(r['scores'][k] for r in rows) if n else None,
                                full=sum(r['scores'][k] == 100 for r in rows)) for k in TASKS},
                counts={k: sum(r['times'][k] is not None for r in rows) for k in EVENTS},
                latency=median(delays) if delays else None,
                model_calls=sum(len(r['decisions']) for r in rows), changes=changes,
                changed=sum(changes.values()), changed_seeds=[r['seed'] for r in rows if r['changed']])


def rate(x, n):
    return f'{x}/{n} ({100*x/n:.1f}%)' if n else None


def seed_list(values):
    return '、'.join(map(str, values)) or '无'


def markdown(rows, groups, common):
    out = [f'# 三木联合测试 · 已完成 {len(rows)}/{len(ARMS)*len(EVAL_SEEDS)} 局', '',
           '三组共用白天流程和庇护安全条件。多个动作合法时，规则组选首项，另两组分别使用冻结 BC 和冻结 DAPG。'
           '本轮不使用案例修正、模型融合或离线矿点。测试采用自然出生、128×128 标准观测、逐刻行动和奖励屏蔽。','',
           f'整日按课程 summarize 统计，至少存活 {DAY_COMPLETION_STEPS} 刻且结束时仍存活。'
           '各组仅统计已结束且通过核对的局。未完成的地图不计作失败。','']
    table(out, ['组别', '已完成', '整日达成', '存活刻数中位数', '未完成地图'],
          ((ARMS[a], f"{g['n']}/{len(EVAL_SEEDS)}",
            rate(g['official']['completed_day_count'], g['n']) if g['n'] else None,
            g['official']['median_survival_steps'] if g['n'] else None, seed_list(g['missing']))
           for a, g in groups.items()))
    out += ['## 各项任务的成功率和平均分', '',
            '每项满分 100。按任务时限、前置里程碑和成功标志复核，分母包含未进入该任务的已结束局。'
            '独立庇护限 2400 刻内封顶，日落前封顶另看 12600 刻内的里程碑。生存一天任务的成功标志按任务表记录。'
            '任务内得分不直接折算作业总评。','']
    table(out, ['任务', '时限', '成功标志', *[f'{a}{k}' for a in ARMS.values() for k in ('成功率', '均分')]],
          ([NAMES[key], task.horizon, task.success_key] +
           [v for g in groups.values() for v in (rate(g['skills'][key]['success'], g['n']),
            f"{g['skills'][key]['mean']:.1f}" if g['n'] else None)] for key, task in TASKS.items()))
    out += ['## 整局事件与庇护决策', '',
            '按整局记录统计事件，可能晚于任务时限。确认封顶要求消耗方块、井深至少两格且看不到天空。'
            '日落前封顶单独读取课程里程碑。','']
    table(out, ['事件', *ARMS.values()],
          ([title] + [rate(g['counts'][key], g['n']) for g in groups.values()]
           for key, title in EVENTS.items()))
    table(out, ['组别', '封顶用时中位数（刻）', '模型决策次数', '与规则不同', '改选地图', '规则首选 → 执行（次数）'],
          ((ARMS[a], g['latency'], g['model_calls'] if g['n'] else None, rate(g['changed'], g['model_calls']),
            seed_list(g['changed_seeds']) if g['model_calls'] else None,
            '，'.join(f'{k} ({v})' for k, v in g['changes'].items()) or None) for a, g in groups.items()))
    out += ['耗时仅统计确认封顶的局，从转入庇护起算。模型决策只计多候选时真实执行的宏动作。'
            '改选依据该局同一观测下的规则首选，改选次数不等于成功次数。','',
            '## 同种子对照', '',
            f'三组均完成的地图共 {len(common)} 张，依次为 {seed_list(common)}。相同种子的自然出生位置、朝向和白天轨迹可能不同。'
            '跨局分差不能单独证明模型带来的收益。','']
    lookup = {(r['arm'], r['seed']): r for r in rows}
    if common:
        table(out, ['地图', '三组出生位姿相同', '规则 / BC / DAPG 转庇护刻', '规则 / BC / DAPG 日落前封顶刻',
                    '规则 / BC / DAPG 存活刻'], (matched(seed, [lookup[a, seed] for a in ARMS]) for seed in common))
    out += ['## 逐局任务分与决策', '', '地图链接指向原始结果。出生位姿顺序为 X、Y、Z、水平角和俯仰角。','']
    table(out, ['组别', '地图', '存活刻', '生命', '饱食', *NAMES.values()],
          ([ARMS[r['arm']], f"[{r['seed']}]({r['arm']}/{r['seed']}/result.json)", r['episode']['survival_steps'],
            r['episode']['life'], r['episode']['food'], *(f'{x:g}' for x in r['scores'].values())] for r in rows))
    table(out, ['组别', '地图', '出生位姿', '交接原因', '转庇护', '确认封顶', '日落前封顶', '决策', '改选'],
          ((ARMS[r['arm']], r['seed'], r['spawn'], r['stop'], r['times']['entry'], r['times']['roof'],
            r['times']['sunset'], len(r['decisions']), r['changed']) for r in rows))
    out += ['## 安全记录', '',
            '记录每次检测到生命下降时的游戏刻、阶段、损失生命值及过去 18 刻最高点到当前的高度差。'
            ' 高度差包含跳起的高度，不能单独用来判断伤害来源。','']
    table(out,['组别','地图','掉血事件','地面控制器识别的落地伤害'],
          ((ARMS[r['arm']],r['seed'],r['damage'] or None,r['impacts'] or None) for r in rows))
    if rows:
        out += [f"统一源码版本 `{rows[0]['version_sha']}`。", '']
    out += ['[逐局得分及事件时刻](scores.csv) · [逐次模型决策](decisions.csv) · [完整汇总](summary.json)', '']
    return '\n'.join(out)


def matched(seed, rows):
    poses = [r['spawn'] for r in rows]
    same = '是' if poses[0] == poses[1] == poses[2] else '否'
    def display(values):
        return ' / '.join('—' if v is None else str(v) for v in values)
    return (seed, same if all(poses) else None, display(r['times']['entry'] for r in rows),
            display(r['times']['sunset'] for r in rows), display(r['episode']['survival_steps'] for r in rows))


def save_csv(folder, rows):
    with (folder/'scores.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arm', 'seed', 'ticks', 'completed_day', 'life', 'food', *POSE, *TASKS,
                         *('ok_'+k for k in TASKS), *('tick_'+k for k in EVENTS), 'stop',
                         'seal_latency', 'model_calls', 'changed'])
        for r in rows:
            ep = r['episode']
            writer.writerow([r['arm'], r['seed'], ep['survival_steps'], r['completed_day'], ep['life'], ep['food'],
                             *(r['spawn'] or [None]*len(POSE)), *r['scores'].values(), *r['success'].values(),
                             *r['times'].values(), r['stop'], r['latency'], len(r['decisions']), r['changed']])
    with (folder/'decisions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arm', 'seed', 'tick', 'depth', 'allowed', 'rule', 'action', 'changed'])
        for r in rows:
            for d in r['decisions']:
                writer.writerow([r['arm'], r['seed'], d['tick'], d['depth'], ' '.join(d['allowed']),
                                 d['rule'], d['action'], d['changed']])


def report(run_dir):
    folder = Path(run_dir).resolve()
    check(folder.is_dir(), f'找不到测试目录 {folder}')
    rows, groups, hashes = [], {}, set()
    common = set(EVAL_SEEDS)
    for arm in ARMS:
        members = []
        for seed in EVAL_SEEDS:
            path = folder/arm/str(seed)
            file = path/'result.json'
            if not file.is_file():
                continue
            result = json.loads(file.read_text(encoding='utf8'))
            if not result['done']:
                continue
            try:
                members.append(score(result, path, arm, seed))
            except (ValueError, KeyError, OSError) as exc:
                raise ValueError(f'{file} 核对失败，{exc}') from exc
        if members and arm != 'rules':
            weights = {r['weight_sha'] for r in members}
            check(len(weights) == 1 and not weights & hashes, f'{arm} 权重变动或两组共用权重')
            hashes.update(weights)
        groups[arm] = aggregate(members)
        common.intersection_update(r['seed'] for r in members)
        rows.extend(members)
    for key in ('version_sha', 'mining_sha', 'trunk_sha'):
        check(len({r[key] for r in rows}) <= 1, f'跨局 {key} 不一致')
    common = [seed for seed in EVAL_SEEDS if seed in common]
    summary = dict(seeds=EVAL_SEEDS, common=common, completed=len(rows), arms=groups, rows=rows)
    (folder/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf8')
    (folder/'REPORT.md').write_text(markdown(rows, groups, common), encoding='utf8')
    try:
        save_csv(folder, rows)
    except PermissionError as exc:
        print('CSV 可能被占用，最新数据见 summary.json', exc, flush=True)
    print('SCORED', {arm: g['n'] for arm, g in groups.items()}, 'COMMON', common, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    report(parser.parse_args().run_dir)
