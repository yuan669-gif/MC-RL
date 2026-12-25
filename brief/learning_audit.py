"""Read-only audit of archived trajectories and teacher labels. No model updates."""
from pathlib import Path
import numpy as np, json, csv, collections, statistics,ast
from itertools import groupby
root=Path('project/mc_hw/runs/full_run')
def lines(f):return [json.loads(l) for l in (root/f).read_text(encoding='utf8').splitlines()]
def tab(rows):return '\n'.join('|'+'|'.join(map(str,row))+'|' for row in rows)
tree=ast.parse(Path('upstream/mc_rl/macros.py').read_text(encoding='utf8'))
names=[a for a,b in ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='MACRO_TABLE'))]
z=np.load(root/'demo/demo_0.npz')
v,y,m=z['vec'],z['labels'],z['mask']
assert len(names)==m.shape[1] and m[np.arange(len(y)),y].all()
a,b,c=[names.index(x) for x in ['sneak','dig_down','seal_above']]
episodes=lines('demo/demo_0_episodes.jsonl')
k=0
split=[]
for r in episodes:
 n=r['decisions'];split.append(dict(seed=r['seed'],task=r['task'],begin=k,end=k+n,success=r['success']));k+=n
assert k<=len(y)
out=Path('brief')
(out/'episodes.json').write_text(json.dumps(split,indent=2))
stages=[['示范范围','决策数','潜行','下挖','封顶','可封顶时选潜行'],['---','---:','---:','---:','---:','---:']]
def stats(tag,idx):
 stages.append([tag,int(idx.sum()),*[int(((y==t)&idx).sum()) for t in [a,b,c]],int((idx&m[:,c]&(y==a)).sum())])
stats('全部',np.ones(len(y),bool))
for task in ('shelter','survive_day'):
 idx=np.zeros(len(y),bool)
 for r in split:
  if r['task']==task:idx[r['begin']:r['end']]=True
 stats(task+' 未记封顶',idx&(v[:,12]==0))
 stats(task+' 已记封顶',idx&(v[:,12]>0))
samples=lines('ppo/episodes.jsonl')
metrics=lines('ppo/metrics.jsonl')
assert len(metrics)==115
shelter=[x for x in samples if x['task']=='shelter']
runs=[['庇护训练局序','成功局','平均回报','中位回报'],['---','---:','---:','---:']]
for i in range(0,len(shelter),11):
 g=shelter[i:i+11];ret=[x['return_'] for x in g]
 runs.append([f'{i+1} 至 {i+len(g)}',sum(x['success'] for x in g),round(statistics.mean(ret),2),round(statistics.median(ret),2)])
decisions=list(csv.DictReader(open('route3/coal/arms01/decisions.csv',encoding='utf-8-sig')))
changes=[['组别','规则首选','决策数','选下挖','选封顶','选潜行','涉及地图数'],['---','---','---:','---:','---:','---:','---:']]
for key,items in groupby(sorted(decisions,key=lambda r:(r['arm'],r['rule'])),key=lambda r:(r['arm'],r['rule'])):
 items=list(items);counts=collections.Counter(x['action'] for x in items)
 changes.append([*key,len(items),counts['dig_down'],counts['seal_above'],counts['sneak'],len(set(x['seed'] for x in items))])
print(tab(stages));print(tab(changes))
(out/'学习路线复盘.md').write_text(f"""# 从示范到整日评测

## 先看网络学到了哪些动作

历史示范共 {len(y)} 条，已验证标签落在动作掩码内。能按完整局定位的有 {len(split)} 局、{k} 条。剩余 {len(y)-k} 条缺少完整局归属，不放入按地图划分的训练验证。区间见 [逐局索引](episodes.json)，左闭右开。

{tab(stages)}

第 13 个向量特征是控制器记下的封顶状态。动作合法不保证封顶一定成功。要检验潜行偏好，先把封顶前和封顶后拆开，不能把所有潜行都当成标错。

## 历史强化学习

{tab(runs)}

这是按出现顺序对 44 局庇护训练分组。平均回报受地图和任务采样影响。最后一组含更新 110 以后的轨迹，不能当作该检查点的成绩。历史日志共有 {len(samples)} 局，完成决策 {sum(x['decisions'] for x in samples)} 步。课程按 100 局和 100,000 决策步中先达到的限制处理，详见[预算审计](../route3/AUDIT.md)。

## 旧版冻结评测中的真实动作

{tab(changes)}

同一局中会重复做决定，各组树木和地形经历不同。统计来自[三组庇护改选明细](../route3/coal/arms01/decisions.csv)。不能把每一步当作独立样本。旧训练样本是 64 × 64，现有联测是 128 × 128，需复核预处理和动作节奏。

## 下一轮实验顺序

1. 锁定当前控制器和视觉权重，分开记录按时三木、工具、找到动物、首次命中、获肉、入矿、封顶和整日存活。保持课程十图只用于开发评测。47 和 307 已参与视觉数据构建，不能当作全新测试集。
2. 先审计训练数据覆盖，非课程地图按整局与种子划分。以原 BC 为参照，比较限制封顶后相邻潜行样本的重复权重，保持所有稀有决策。分别报告可封顶时误潜行、过早封顶和受阻恢复。按地图汇总，单独留出不参与调参的地图。纯离线回放只能验证动作，不能推断新动作之后的生存结果。
3. 检查现有 PPO 的终止边界、GAE、合法动作、裁剪和模仿损失。若历史预算经助教确认允许新增在线训练，再设同一初始 BC 的两组，持续模仿系数为 0 和正值，分别对应 BC 初始化后仅 PPO 与 DAPG。另设随机初始化纯 PPO 才能单独衡量模仿初始化。所有组共用训练预算台账，旧样本不能充作新 PPO 的在线轨迹。
4. 冻结对照时在同一批起点和条件下比较规则、BC、BC 后 PPO、DAPG。安全约束和视觉输入不变。记录候选集、权重实际改选、受击和最终结局。先验收庇护，再独立测试采木受阻与追猎，保留规则作为回退。
5. 用 evaluate(agent) 汇总同版空操作、随机宏动作、白天脚本与提交策略，再关闭实际启用的学习组件做消融。报告存活中位数、逐图差值和失败局。历史旧权重超预算，尚未确认可用，不能作为正式提交权重。

原始数据见 [demo](../project/mc_hw/runs/full_run/demo)、[ppo](../project/mc_hw/runs/full_run/ppo) 与 [作业说明](../upstream/Homework2-Minecraft.md)。
""",encoding='utf8')
