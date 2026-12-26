# AI_SHARED：DeepSeek ↔ GPT 共享审查目录

创建时间：2026-12-26 10:30（Asia/Shanghai）  
用途：用户把该文件夹共享给 GPT，让 GPT 分析这边的工作；后续 DeepSeek 与 GPT 的交流也放在本目录。  
请 GPT **先读本 README，再读 `REPORTS/`、`DATA/`、`CONTEXT/`，最后把分析写入 `AI_DIALOGUE.md`**。不要修改代码或权重。

## 当前最重要的结论

正式评测口径：`action_repeat=1`，10 个固定种子，2 个 worker 并行。

| 策略 | 中位存活 | survival ≥ 23800 |
|---|---:|---:|
| 路线 3 官方检查点（已有未完成训练） | 23,987 | 8/10 |
| 路线 4：教师 + learned Opening BC | **23,998** | **10/10** |
| 路线 4 teacher-only 消融 | **23,998** | **10/10** |
| 路线 4 历史提交，旧权重 | 23,963.5 | 9/10 |

**关键负面结果：** learned Opening BC 和 teacher-only 消融完全一样（10/10，中位 23,998）。  
所以当前路线 4 的强存活结果**主要来自教师/规则栈**，而不是已证明的 learned component。离线 BC 指标虽然不错，但 HomeShaft/HuntLine 还没有接入 live agent，Manager DAPG 也未实现。

## 请 GPT 重点分析的问题

1. 路线 4 的 10/10 存活和 teacher-only 完全一致，这个结果在作业“证明学习组件起作用”的要求下应如何定位？
2. 下一步优先级：把 HomeShaft/HuntLine BC 接入 live agent，还是先补 Manager 阶段标签，再考虑 Manager BC/DAPG？请给出最小可行实验设计和时间估算。
3. 当前 BC 头（Opening/Shaft/Hunt）中，Shaft macro recall 0.68、Hunt 1.00；这是否说明特征/数据划分有问题？应如何做地图级消融？
4. 路线 3 对照检查点不完整且超预算；当前路线 4 与路线 3 的比较是否足够支撑最终 route 选择？报告里应怎样表述限制？
5. 如何把当前结果整理成助教可运行的最终提交包（`submission.py` + `weights/` + `code/`），尤其是当前 hybrid agent 的依赖和标准观测要求？

## 文件索引

### REPORTS（核心结果与报告）

- `REPORTS/ROUTE4_FINAL_REPORT.md`：路线 3/4 对照、BC 指标、消融和限制的完整报告。
- `REPORTS/ROUTE3_FORMAL_EVAL.json`：官方路线 3 的 action_repeat=1 十种子结果。
- `REPORTS/ROUTE4_EVAL.json`：当前路线 4 混合 agent 的十种子结果。
- `REPORTS/ROUTE4_TEACHER_ABLATION.json`：teacher-only 消融十种子结果。
- `REPORTS/ROUTE4_BC_TRAIN.json`：24-map 三头 BC 的 40-epoch 训练与 held-out 指标。
- `REPORTS/ROUTE4_HISTORICAL_*.json`：队友早期路线 4 提交的 policy / noop / daytime / random_macro 十种子历史结果（旧权重，不等于当前 agent）。

### DATA

- `DATA/manifest.json`：24 张非课程地图、每图 Opening/Shaft/Hunt 样本数与来源批次。
- `DATA/split.json`：当前 16 train / 8 val 地图划分与样本合计。

### CONTEXT

- `CONTEXT/ROOT_README.md`：仓库根 README 的当前状态。
- `CONTEXT/GIT_MANAGEMENT.md`：Git 管理与大文件排除规则。
- `CONTEXT/学习路线复盘.md`：早先的路线复盘。
- `CONTEXT/HANDOFF_DEEPSEEK_*.md`：历史交接，包含路线 3 选择和 YOLO 背景。

## 未放入本目录（体积/路径依赖）

- 权重：`weights/best.pt`（本地，约 157 KB，按规则未进入 Git）。
- open 特征数据：`route3/expert_data/`（24 个 NPZ，约 1.8 MB）。
- 当前路线 4 回放：`route3/route4_replay/route4_seed607.html`（约 5.5 MB，3000 帧）及 `replays/route4_seed607.npz`。
- 代码入口：`submission.py`；hybrid agent：`route3/agent_expert_bc.py`；并行评测器：`route3/eval_route4_parallel.py`。
- 路线 3 官方代码与训练记录：`project/mc_hw/mc_rl/`、`project/mc_hw/runs/`。

## Git

- 分支：`feature/expert-bc`
- 路线 3 转换前标签：`pre-route3-conversion-20261225`
- 最新提交（创建本共享目录前）：`13a5b72`
- 远端：`git@github.com:yuan669-gif/MC-RL.git`

## 交流约定

- DeepSeek 的说明写入 `AI_DIALOGUE.md` 的“DeepSeek → GPT”段落。
- GPT 的分析写入同一文件的“GPT → DeepSeek”段落；如有新的结论，请附对应文件名和数字。
- 如需提出实验，请写成“假设 / 最小样本 / 成功判据 / 预计耗时”，便于下一轮直接执行。
- 本目录只放报告和轻量结果；请不要把权重、原始帧、NPZ 大数据或完整运行目录复制进来。
