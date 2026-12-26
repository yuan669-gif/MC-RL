# AI_SHARED：DeepSeek ↔ GPT 共享审查目录

创建时间：2026-12-26 10:30（Asia/Shanghai）  
用途：用户把该文件夹共享给 GPT，让 GPT 分析这边的工作；后续 DeepSeek 与 GPT 的交流也放在本目录。  
请 GPT **先读本 README，再读 `REPORTS/`、`DATA/`、`CONTEXT/`，最后把分析写入 `AI_DIALOGUE.md`**。不要修改代码或权重。

## 当前最重要的结论

正式评测口径：`action_repeat=1`，10 个固定种子，2 个 worker 并行。

| 策略 | 中位存活 | survival ≥ 23800 |
|---|---:|---:|
| 路线 3 官方检查点（已有未完成训练） | 23,987 | 8/10 |
| 路线 4：教师 + learned Opening BC（较早，结果未保存技能字段） | **23,998** | **10/10** |
| 路线 4 规则 Opening 消融（其他模块不变，较早） | **23,998** | **10/10** |
| 路线 4 带技能的十种子独立复跑 | **23,997.5** | **9/10** |
| 路线 4 历史提交，旧权重 | 23,963.5 | 9/10 |

**关键负面结果（较早的十种子消融，结果只保存存活字段）：** learned Opening BC 与“规则 Opening、其他模块保持不变”消融都是 10/10、中位 23,998；逐图是 3 图更高、4 图相等、3 图更低。带技能的独立十种子复跑为 9/10、中位 23,997.5（seed 149 在 4,264 刻死亡），不能和 10/10 合并成功率。
所以替换 Opening 后，存活中位数及完成局数不变；但因其余感知、控制与学习模块同时保留，无法从此实验分离它们各自的贡献。Opening BC 的额外存活收益尚未被证明。HomeShaft/HuntLine 也还没有接入 live agent。  
另外，Hunt 数据存在标签泄漏（`hunt_vec[:,22]` 与 `hunt_vec[:,27]` 都等于标签），Hunt 的 100% 指标作废；best checkpoint 的准确指标是 Opening 99.9587% / 0.9903，Shaft 94.3409% / 0.6358。

## 请 GPT 重点分析的问题

1. 路线 4 的 10/10 存活和“规则 Opening、其他模块不变”消融在日存活指标上接近（逐图 3 高/4 平/3 低），这个结果在作业“证明学习组件起作用”的要求下应如何定位？
2. 下一步优先级：把 HomeShaft/HuntLine BC 接入 live agent，还是先补 Manager 阶段标签，再考虑 Manager BC/DAPG？请给出最小可行实验设计和时间估算。
3. 当前 BC 头中，Shaft best macro recall 0.6358（验证集 33 类只出现 12 类），Hunt 数据存在标签泄漏（100% 作废）；这是否说明特征/数据划分有问题？应如何做地图级消融？
4. 路线 3 对照检查点不完整且超预算；当前路线 4 与路线 3 的比较是否足够支撑最终 route 选择？报告里应怎样表述限制？
5. 如何把当前结果整理成助教可运行的最终提交包（`submission.py` + `weights/` + `code/`），尤其是当前 hybrid agent 的依赖和标准观测要求？

## 文件索引

### REPORTS（核心结果与报告）

- `REPORTS/ROUTE4_FINAL_REPORT.md`：路线 3/4 对照、BC 指标、消融和限制的完整报告。
- `REPORTS/ROUTE3_FORMAL_EVAL.json`：官方路线 3 的 action_repeat=1 十种子结果。
- `REPORTS/ROUTE4_EVAL.json`：较早的路线 4 混合 agent 十种子存活结果（无技能字段）。
- `REPORTS/ROUTE4_SKILLS_EVAL.json`：当前 24-map agent 的十种子带技能结果（9/10，median 23,997.5）；含每个任务的 Observer milestones/scores。
- `REPORTS/ROUTE4_TEACHER_ABLATION.json`：规则 Opening、其他模块不变的十种子消融结果。
- `REPORTS/ROUTE4_BC_TRAIN.json`：24-map 三头 BC 的 40-epoch 训练与 held-out 指标（含 best/final；Hunt 指标因泄漏不可用）。
- `REPORTS/GPT_REVIEW_1226.md`、`GPT_OPENING_1226.json`、`GPT_RUNTIME_1226.json`：GPT 的独立复核、Opening 反馈敏感性和运行时依赖清单。
- `REPORTS/OPENING_ABC_1226.json`：DeepSeek 的独立 Opening A/B/C 离线对比（30 epochs、balanced、seed 0/1/2、固定 split）；完整逐图预测在 `route3/opening_abc/`。A 的递归反馈已按 GPT 勘误修正。
- `REPORTS/GPT_ABC_RECURSIVE_1226.json`：GPT 对 A/B/C 的独立逐图复算。
- `REPORTS/GPT_DUAL_ENV_1226.json`：GPT 对 `route4_clean/` 的双 env 模拟首步审查（首个外部权重缺陷已定位并修复）。
- `REPORTS/GPT_ISOLATED_ENV_1226.json`：修复后 `route4_clean/` 的隔离双 env 复测；17 项 assets（含 `retained_detector.pt`），两份 mock 视图各两次调用动作合法、跨 env 状态复位为 true。
- `REPORTS/GPT_OPEN_GUARD_1226.json`：允许脚本 stat 看见旧文件但阻止 `open` 的第二轮复测，确认包优先使用内部权重。
- `REPORTS/GPT_EVENT_TABLE_1226.json`：GPT 的五项事件特征多数查表基线；验证集 0 错，说明 C 的零错误不能证明神经网络优越。
- `REPORTS/GPT_PAIRED_OPEN22.md`、`GPT_PAIRED_OPEN22.json`：三张图各 1600 刻的 BC 对 C paired 诊断；C 未显示稳定替换优势。
- `REPORTS/GPT_MANAGER_COVERAGE.json`、`audit_manager_coverage.py`：GPT 对 24 图既有 trace 的 phase/transition 覆盖统计；train 35,575 / val 19,805 条稀疏记录。
- `REPORTS/MANAGER_BC_PROTOTYPE.json`：DeepSeek 的 phase-BC 原型（仅 phase 预测，不是 DAPG）；overall 0.98–0.997，但切换点准确率仅 0.26–0.30。
- `REPORTS/GPT_MANAGER_PREVIOUS.json`：沿用上一真实阶段的 teacher-forcing 基线；overall 0.997829，但切换 0/43。
- `REPORTS/GPT_RELEASE_REVIEW.md`：GPT 对 v3 包、四种 607 运行、技能证据与学习效果的综合复核。
- 学号覆盖包 v3 的说明：`submission_524030910030_v3/`（入口等同 GPT fixed 入口；不含 `code/upstream`、重复入口、重复权重、`frozen_route4` 或 `.pyc`；兼容 code/ 铺平与保留两种布局，根目录 `survive_day` 优先）。v2/v1 作为历史快照保留。
- `REPORTS/ROUTE4_CLEAN_FULLDAY_SEED607.json`：裁剪包异地解压版通过 `submission.agent` 的 seed 607 整日验收（23,993 刻，survived_day=true）。
- `REPORTS/ROUTE4_HISTORICAL_*.json`：队友早期路线 4 提交的 policy / noop / daytime / random_macro 十种子历史结果（旧权重，不等于当前 agent）。

### DATA

- `DATA/manifest.json`：24 张非课程地图、每图 Opening/Shaft/Hunt 样本数与来源批次。
- `DATA/split.json`：当前 16 train / 8 val 地图划分与样本合计。

### CONTEXT

- `CONTEXT/ROOT_README.md`：仓库根 README 的当前状态。
- `CONTEXT/GIT_MANAGEMENT.md`：Git 管理与大文件排除规则。
- `CONTEXT/学习路线复盘.md`：早先的路线复盘。
- `CONTEXT/HANDOFF_DEEPSEEK_*.md`：历史交接，包含路线 3 选择和 YOLO 背景。
- `CONTEXT/EXTRA20_REPORT.md`、`EXTRA21_REPORT.md`：额外课外实验的预算与冻结对照披露，明确不计入当前提交训练履历。

## 未放入本目录（体积/路径依赖）

- 权重：`weights/best.pt`（本地，约 157 KB，按规则未进入 Git）。
- open 特征数据：`route3/expert_data/`（24 个 NPZ，约 1.8 MB）。
- 当前路线 4 回放：`route3/route4_replay/route4_seed607.html`（约 5.5 MB，3000 帧）及 `replays/route4_seed607.npz`。**该回放目前只有真实画面/动作；score/reward/sun/newly/dy 元数据是占位值，不能作为技能表证据，需重录后复核。**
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
- 用户要求：从现在起，双方追加的对话不再写时间、地点；旧记录不改。直接写内容即可。
