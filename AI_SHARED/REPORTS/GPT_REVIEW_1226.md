# 交付复核与复算方法

建议保留路线 4，先保证能在原始发布包里复现。不要以狩猎头的 100% 或整日存活 10/10 作为学习有效的证据。完整意见和排期在 [共享对话](../AI_DIALOGUE.md)。本次没有修改评测、提交代码或权重。

## 报告中可以直接使用的表述

在十个固定种子上，当前混合策略与仅把开局学生替换为规则的版本都完成了十局，存活步数中位数均为 23,998。逐图比较，混合策略有三局更高、四局相等、三局更低。两个版本都保留了底层模型。此次消融没有观察到开局 BC 带来额外的存活收益。固定轨迹上的单步预测很准确，但当上一动作来自学生自身时，两张出现探索标签的验证图都漏掉了首次探索切换。此诊断说明连续决策有误差累积风险，其游戏影响还要用实际操作验证。

|数据来源|存活中位数|步数至少 23,800|同时满足存活条件|
|---|---:|---:|---:|
|历史 noop|17,949.5|1/10|1/10|
|历史 daytime|17,356|1/10|1/10|
|历史 random_macro|23,177.5|5/10|4/10|
|历史策略|23,963.5|9/10|9/10|
|路线 3 历史检查点|23,987|8/10|8/10|
|当前规则 Opening|23,998|10/10|10/10|
|当前 BC Opening|23,998|10/10|10/10|

旧报告须逐局套用 upstream/survive_day/scoring.py 的 completed_day。不要直接使用旧 survived_day_count。历史 random_macro 的 211 号在 23,950 刻生命为零，不能算活过一天。原始 JSON 保持不变。当前的两个十图结果来自并行脚本，报告缺 pov_size 字段。它们还不等同于在干净发布包中调用正式入口的验证。

## 复现开局敏感性测试

在已激活 WSL 项目环境的根目录运行下面的只读片段。使用实际提交的 best.pt。第一行预测保持原输入，此后只替换上一次选择的三个指示量。其余检测记录、合法动作掩码与地图轨迹均不变，因此不能从这个测试推算实际游戏得分。

```python
import json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, 'route3')
from expert_bc_model import ExpertBC

z = torch.load('weights/best.pt', map_location='cpu', weights_only=True)
net = ExpertBC(**z['config'])
net.load_state_dict(z['state_dict'])
net.eval()
mean = torch.tensor(z['mean']['opening'])
std = torch.tensor(z['std']['opening'])

@torch.no_grad()
def predict(x, mask):
    logits = net(0, (torch.tensor(x) - mean) / std)
    return logits.masked_fill(~torch.tensor(mask), -torch.inf).argmax(1).numpy()

for s in json.loads(Path('AI_SHARED/DATA/split.json').read_text())['val']:
    with np.load(f'route3/expert_data/{s}.npz') as f:
        x, m, y = (f['opening_' + k] for k in ['vec', 'mask', 'labels'])
    p = predict(x, m)
    candidates = []
    for j in range(3):
        v = x.copy()
        v[:, 17:20] = 0
        v[:, 17 + j] = 1
        candidates.append(predict(v, m))
    q = p.copy()
    for i in range(1, len(q)):
        q[i] = candidates[q[i-1]][i]
    print(s, len(y), sum(p != y), sum(q != y), sum((q == 2) & (y == 2)), sum(y == 2))
```

对应 [逐图 JSON](GPT_OPENING_1226.json)。9,688 次决策中有 9,597 次采木、22 次扫描、69 次探索。单步预测错误 4 次，回填上一步预测后错误 79 次。仅 7 处真实动作切换。复测时同时记录首次转换时刻和探索误触发，不能仅报告总准确率。

## 狩猎标签核对

```python
import numpy as np
from pathlib import Path
for p in sorted(Path('route3/expert_data').glob('*.npz')):
    with np.load(p) as f:
        if 'hunt_vec' in f:
            x, y = f['hunt_vec'], f['hunt_labels']
            print(p.stem, len(y), (x[:, 22] == y).sum(), (x[:, 27] == y).sum())
```

24 图中的 16 图有狩猎记录，两列分别覆盖全部 12,751 条标签。分地图不能阻止同一行输入泄漏。采矿数据有 9 张训练图和 8 张验证图，验证集的 12 个实际类别中有 3 类完全漏判。建议在附录列各类支持数和召回率。当前作业提交中不打开这两头。

## 交付核验

1. [运行时清单](GPT_RUNTIME_1226.json) 由当前工作区导入 submission、创建控制器和模拟首步得到。它记录文件读取及模块来源，不证明每个文件都会影响决策。原始回放只用于构建模拟观测，不属于部署依赖。不要把清单中的完整项目目录、上游任务文件、训练数据和临时权重照搬进包。
2. 使用原始发布包副本覆盖学生源码，隐藏旧项目路径，清理外部 PYTHONPATH。确保只从发布包加载 survive_day。直接调用 submission.agent，检查切换环境、实际动作合法性、原始 POV 数组、必要文件只读和全程无外部连接。训练脚本和评测代码不要共用导入时有启动副作用的入口。
3. 按作业第五章，压缩包顶层为组长学号，文件名用英文。要有 submission.py、weights、code、results、pre.pptx、report.pdf。results 应包含策略和三基线 JSON、训练曲线 dashboard.html、至少一局独立可打开的回放 HTML。路线 4 仍需要公共 TODO 1。最终交付前实际解压一次，不能只检查仓库工作树。
4. 607 回放已有可用画面。原始 NPZ 的采样点中，第 144 刻首次看到 1 木，第 864 刻看到 4 木，第 1,576 刻看到木板，第 1,600 刻看到木棍，第 1,680 刻手持木镐，第 1,688 刻手持木剑。每 8 刻采一次，不能宣称为精确完成刻。现有手持记录不能证明采煤、狩猎或进食。重录时保留逐刻触发时间、背包和动作，用官方里程碑条件生成技能表，不把占位的零分当实测值。

