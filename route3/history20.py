"""Read only. Do not truncate or modify any run."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
p=H.parent/'project/mc_hw/runs/full_run/ppo'
def load(n):return [json.loads(t) for t in (p/n).read_text().splitlines()]
e=load('episodes.jsonl')
m=load('metrics.jsonl')
c=json.loads((p/'config.json').read_text())
steps=c['rollout_steps']*c['num_envs']
assert all(a['ticks']<b['ticks'] for a,b in zip(e,e[1:]))
assert all(r['decisions']>0 for r in e)
assert all(sum(r['ticks']<=a['ticks'] for r in e)==a['episodes'] for a in m)
def upto(i):return sum(r['decisions'] for r in e[:i])
rows=['# 旧在线训练的原始计数','','按原日志完成顺序统计。所有记录的累计时钟都向前推进，未发现零决策或重复整行。单环境的每次完整更新包含 256 个决策。按完成时钟同更新日志交叉检查。','','|范围|完成局数|已完成局的决策数|含未完局的完整更新步数|','|---|---:|---:|---:|']
for name,n,k in [('上限截面',100,'未按此处保存'),('最近权重',m[109]['episodes'],110*steps),('最后更新',m[-1]['episodes'],m[-1]['update']*steps),('全部已结束局',len(e),'未保存尾部完整更新')]:
    rows.append(f'|{name}|{n}|{upto(n)}|{k}|')
rows+=['',f"零分 {sum(q['score']==0 for q in e)} 局，零回报 {sum(q['return_']==0 for q in e)} 局，相同地图和任务重复使用 {len(e)-len(set((r['task'],r['seed']) for r in e))} 次。相同地图可有多条不同轨迹。零分、失败和未保存进权重都没有抵消实际交互。",'','|任务|局数|零分|成功|决策数|','|---|---:|---:|---:|---:|']
for task in sorted({r['task'] for r in e}):
    z=[r for r in e if r['task']==task]
    rows.append(f"|{task}|{len(z)}|{sum(r['score']==0 for r in z)}|{sum(r['success'] for r in z)}|{sum(r['decisions'] for r in z)}|")
rows+=['','原文件 SHA-256 校验值','']+[f"- {n} `{hashlib.sha256((p/n).read_bytes()).hexdigest()}`" for n in ('episodes.jsonl','metrics.jsonl','last.pt')]
(H/'history20.md').write_text(chr(10).join(rows),encoding='utf8')
print(chr(10).join(rows[:12]))

