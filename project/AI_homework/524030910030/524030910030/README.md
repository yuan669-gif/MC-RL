# Current selected submission: frozen BC wood + safety

`submission.py` now loads the user-selected frozen BC wood/safety checkpoint from `weights/best.pt` and the isolated runtime in `code/final_bc_wood/`.
Wood action selection uses the learned RGB/state policy. Recipe planning, water/stall safety and survival scheduling remain explicit. No further wood training is scheduled.

Current training and development evidence: `results/final_bc_wood/`.
The checkpoint was trained for 35 epochs on 5,138 samples; held-out action accuracy was 56.2% on 1,329 samples.
The six reused development seeds are not an independent final test. See `development_summary.json` for actual counts.
**The older ten-seed results, report.pdf, slides and dashboard below describe earlier checkpoints; they are historical and must not be attributed to the currently selected weights. The current checkpoint has not been re-evaluated on the official ten seeds.**

The latest hunting component results are in `results/hunting_temporal_03/`. Readiness passes development checks, approach fails; this unfinished hunting module is not enabled in the final entry.
Importing the entry loads only local relative-path weights; it does not start training, connect to the network or launch Minecraft.

---

# 第二轮改进说明：采木与基础工具链

组长：朱海欣 524030910030；组员：马嘉骏、马铭源、牛泫哲。

本版针对旧版采木、工作台、木剑、木镐全部为零的问题进行改进，采用课程路线4允许的自定义混合策略。

- 采木动作网络：用真实专家与DAgger状态进行行为克隆。
- 树干识别器：用训练轨迹准星标注的RGB中心图块训练小型CNN。准星信息只用于训练标签，推理不读取特权观测。
- 导航控制：树冠、形状、颜色可行性约束，5度微调、连续目标偏好、避免原地转向的短程前进规则。这些属于显式规则。
- 基础合成：采满3根原木后依次制作木板、木棍、工作台，放置工作台，再制作木剑、木镐。这部分属于已知配方规则，不能声称是神经网络学会了合成。
- 生存阶段：完成工具链或达到白天时间上限后，调用上一版训练出的生存策略。

正式评测只读取标准RGB、生命、位置、库存与自身动作记忆。课程survive_day/和mc_rl/tasks.py保持原样。
新检查点为一个文件，内含采木网络、树干识别器与生存网络，使用mc_rl.skill_chain.load_skill_agent加载。

## 预算

旧版在线训练为61777个决策步、100个完成局。
本轮尚未追加PPO或DAgger在线梯度更新，主要是离线有监督重训、12局新专家采集和开发评测。
所有新增示范、开发短局、正式评测应分别列出，开发短局不能计为完整日夜存活成绩。

## 开发记录

先后发现并修复远距离挥击、识别雪地和泥土为树干、相机摆动等问题。
1006–1008用于早期失败调试，1009–1011用于后期开发验证；这些不作为独立最终测试集。
最终固定十种子评测为11、23、47、83、149、211、307、401、503、607，action_repeat=1。
采木模型和控制器在该十种子评测前固定；评测期间不再更新权重或执行分支。

## 使用

先在原课程发布包根目录覆盖code/同路径源码，再放置submission.py和weights/。

```python
from submission import agent
from survive_day.eval import evaluate, write_report
report = evaluate(agent)
write_report(report, 'policy.json')
```

在WSL2/Linux x86_64，Python3.8、JDK8、课程配套MineRL wheel中运行，安装xvfb和x11-xserver-utils。
完整源码运行测试：`python -m unittest discover -s tests -v`。
正式入口不联网、不启动训练；仅初始化模型并加载相对路径权重。


## 本轮正式结果

在相同固定十个种子、action_repeat=1的真实Minecraft评测中：

| 指标 | 旧版 | 新版 |
|---|---:|---:|
|全日存活（≥23800刻）|10/10|9/10|
|中位存活刻|23963|23963.5|
|获得原木|0/10|8/10|
|制作工作台|0/10|7/10|
|制作木剑|0/10|4/10|
|制作木镐|0/10|4/10|

解决了旧版基础技能全部为零的问题，但工具覆盖率仍不稳定；503种子死亡，生存率较旧版下降。
配方与阶段调度是明确规则，不能声称神经网络端到端学会了合成。进食、火把等技能尚未解决。

## 复现与进一步训练

```bash
# 按提交入口直接运行课程官方API
xvfb-run -a python scripts/evaluate_submission.py --out policy_official.json

# 本组扩展评测，额外记录技能和回放
OMP_NUM_THREADS=1 xvfb-run -a python scripts/eval_skills.py \
  --checkpoint weights/best.pt --out runs/eval \
  --seeds 11,23,47,83,149,211,307,401,503,607 \
  --action-repeat 1 --horizon 24000 --workers 3 --record

# 收集针对采木的专家示范，随后离线继续训练
OMP_NUM_THREADS=1 xvfb-run -a python scripts/collect_wood.py --out runs/wood_demos
python scripts/train_wood.py --demos runs/wood_demos/wood_*.npz \
  --init weights/best.pt --survival weights/best.pt --run runs/wood_next --epochs 35
python scripts/train_trunk_detector.py --replay-root runs/wood_demos \
  --base runs/wood_next/skills.pt --out runs/wood_next/skills_visual.pt
```

原始数据集依课程要求未放进压缩包；当前机器的完整训练轨迹仍保留在工作目录的WSL实验文件中。
重新采集时Minecraft引擎有随机性，不承诺得到逐字节相同的权重。

## 结果文件口径

- `results/policy.json`：新版完整十种子结果与权重SHA-256；全日统计始终按存活刻数≥23800。
- `results/formal_raw.json`：保留扩展评测器本次原始输出。早期记录器将其中survived_day用于23800阈值标记；标准policy.json明确标注了按原始包装器规则从步数和生命重建该字段的来源。
- `results/history/policy_v1.json`和三个基线JSON：上一轮历史结果，本次没有重新运行旧版基线。
- `results/ablation.json`与`development.json`：三个开发种子、6000刻短局；不能当作全日成绩。
- `results/replay/`：新版固定模型完整日夜回放复跑，与正式十种子结果分开。
- `results/dashboard.html`：可离线查看新旧对比、技能、真实离线学习曲线和回放链接。

提交时使用本轮improved目录中的`524030910030.zip`替换旧版压缩包。
