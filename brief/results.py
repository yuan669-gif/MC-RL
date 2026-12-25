from pathlib import Path
import json,statistics
p=Path('route3/sprint18')
def read(f):return json.loads(f.read_text(encoding='utf-8'))
seeds=read(p/'config.json')['seeds']
rs=[read(p/str(i)/'result.json') for i in seeds if (p/str(i)/'result.json').exists()]
keys='explore wood craft tools hunt eat torch shelter nightfall survive_day'.split()
names='探索 三木 工作台 木镐 获肉 进食 火把 早期庇护 入夜 整日'.split()
def yes(r,k):return int(r['skills'][k]['success'])
def evt(r,k):return (r.get('mining') or {}).get('times',{}).get(k)!=None or (k=='coal' and 'coal' in r.get('marks',{}).get('torch',{}))
d={k:sum(yes(r,k) for r in rs) for k in keys}
d.update(n=len(rs),median=statistics.median(r['episode']['survival_steps'] for r in rs),mine=sum((r.get('mining') or {}).get('start')!=None for r in rs),coal=sum(evt(r,'coal') or r['final']['coal']>0 or yes(r,'torch') for r in rs),backup=sum(evt(r,'reserve_active') for r in rs),four=sum(r['times'].get('log4')!=None for r in rs),cap=sum((r.get('night') or {}).get('confirmed')!=None for r in rs),stay=sum((r.get('night') or {}).get('stay400')!=None for r in rs))
Path('brief/stats.json').write_text(json.dumps(d))
t=['# 弹性四木与分层采矿 · 整日联测','',f"已结束 {len(rs)}/{len(seeds)} 局。自然出生，空背包，最多两局并行，每局上限 24000 刻。按本地 skills.success 统计。47、307 参与过视觉数据构建，结果用于开发诊断。",'','|任务|达成局数|平均任务分|','|---|---:|---:|']
for k,n in zip(keys,names):t.append(f"|{n}|{d[k]}/{len(rs)}|{statistics.mean(r['skills'][k]['score'] for r in rs):.1f}|")
t+=['',f"存活中位数 {d['median']} 刻。四木 {d['four']} 局，进入采矿 {d['mine']} 局，动用备用镐 {d['backup']} 局，获煤 {d['coal']} 局。确认封顶 {d['cap']} 局，留守 400 刻 {d['stay']} 局。",'','|地图|存活刻数|'+'|'.join(names)+'|采矿退出原因|封顶刻|','|---|'+'---:|'*11+'---|---:|']
for r in rs:t.append(f"|[{r['seed']}]({r['seed']}/result.json)|{r['ticks']}|"+'|'.join('✓' if yes(r,k) else '·' for k in keys)+f"|{(r.get('mining') or {}).get('stop') or '未入矿'}|{(r.get('night') or {}).get('confirmed') or '无'}|")
t+=['','✓ 表示在对应任务时限内成功。早期庇护限 2400 刻，夜间封顶另计。整日以课程存活判定为准。各任务可有部分得分，不能直接折算为作业总分。']
t+=['','## 煤炭与庇护交接','','按实际获煤时间判断所在阶段。阶段退出与任务计分是两套记录。']
for r in rs:
 m=r.get('marks',{}).get('torch',{})
 if 'coal' in m:
  phase=next((v for v in r['transitions'] if v['phase']=='mine'),{})
  t.append(f"- {r['seed']} 号在第 {phase.get('end','未知')} 刻结束采矿，第 {m['coal']} 刻获煤，第 {m.get('torch','未记录')} 刻制作火把，第 {m.get('light','未记录')} 刻点亮。")
(p/'联合复盘.md').write_text(chr(10).join(t),encoding='utf8')
print(d)
