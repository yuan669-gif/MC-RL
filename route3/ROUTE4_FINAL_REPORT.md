# 大作业2：路线3对照与路线4分层BC

日期：2026-12-26  
分支：`feature/expert-bc`  
路线4转换前检查点：`pre-route3-conversion-20261225`（commit `0ea343c`）

## 1. 数据与划分

- 采集了 24 张**非课程**地图：`78101–78112、78201–78204、78301–78304、78501–78504`。
- 课程种子 `11,23,47,83,149,211,307,401,503,607` 只用于最终诊断/评测，不参与训练或验证。
- `route3/expert_data/` 保存紧凑的教师决策特征（24 个 NPZ，约 1.8 MB）：
  - Opening：27,838
  - HomeShaft：36,141
  - HuntLine：12,751
- 路线4训练采用 16 train / 8 val 的地图级划分：
  - train：`78101,78103,78104,78105,78106,78107,78108,78109,78110,78112,78201,78202,78303,78304,78501,78502`
  - val：`78102,78111,78203,78204,78301,78302,78503,78504`
  - train 样本：Opening 18,150 / Shaft 23,100 / Hunt 5,164
  - val 样本：Opening 9,688 / Shaft 13,041 / Hunt 7,587
- 部分地图没有 Shaft/Hunt 标签；这是地图覆盖限制，报告不隐藏。

## 2. 当前多专家BC

模型为共享 trunk、每个专家独立输入层和输出头的 MLP：

- Opening：22 维状态特征，3 个动作，`scan/wood/explore`
- HomeShaft：56 维状态+画面统计特征，33 个动作
- HuntLine：32 维状态+目标特征，2 个动作，`search/pursue`
- 训练：40 epochs，hidden 128，类别加权交叉熵，保存验证集最佳 checkpoint。
- 路线4 BC 报告（`route3/ROUTE4_BC_TRAIN.json`）：
  - Opening：accuracy **0.9983**，macro recall **0.9899**
  - HomeShaft：accuracy **0.9108**，macro recall **0.6819**
  - HuntLine：accuracy **1.000**，macro recall **1.000**
  - best epoch：7

注意：这些是**地图级 held-out 的离线 BC 指标**，不等价于闭环存活结果。HuntLine 的 100% 可能反映目标/模式特征高度可分，需结合真实评测解释。

## 3. 官方路线3的正式十种子对照

在发现路线3代码已存在于 `project/mc_hw` 后，使用官方 `mcrl.py eval`，并修正为正式口径：

- checkpoint：`project/mc_hw/runs/full_run/ppo/last.pt`
- `action_repeat=1`
- 10 个固定种子
- 2 个 Minecraft worker 并行
- 结果：`route3/ROUTE3_FORMAL_EVAL.json`

| 指标 | 路线3（官方管线，已有检查点） | 路线4（队友历史提交，旧权重） | 路线4（本次24-map混合BC） |
|---|---:|---:|---:|
| action_repeat | 1 | 1 | 1 |
| 种子数 | 10 | 10 | 10 |
| 中位存活步数 | **23,987** | 23,963.5 | **23,998** |
| survival >= 23800 | **8/10** | 9/10 | **10/10** |
| 主要失败 | night_monster ×2 | 有 1 局 10,759 | 无 |
| 训练/预算 | 475,117 tick / 175 局；未完成且超 100 局 | 旧历史提交，当前权重未重评 | 24 张数据、16/8 地图划分 |

路线3检查点只有未完成的官方训练记录（目标 2,000,000 tick，实际 475,117 tick；175 局），所以这不是一个公平的“路线3最终完成版”，但这是仓库中可直接得到的官方路线3最高程度结果。

**结论：本次路线4混合BC在正式 action_repeat=1 的 10 个固定种子上 10/10 达到 23800 阈值，中位存活 23,998；路线3为 8/10、中位 23,987。路线4胜出，路线3不再迁移 24 张自定义地图。**

## 4. 路线4：当前分层策略

已实现并提交的路线4代理：

- 底层 Opening 使用新训练的 24-map BC 头；
- HomeShaft、HuntLine、合成、进食、庇护和顶层调度暂时由现有教师规则提供；
- 代理定义：`route3/agent_expert_bc.py`
- 提交入口：`submission.py`（导入 `agent` 成功，`pov_size=128`）
- 权重副本：`weights/best.pt`（本地生成，按 `.gitignore` 不进入 Git）
- 10 种子并行评测器：`route3/eval_route4_parallel.py`
- 本次评测结果：`route3/ROUTE4_EVAL.json`
- 10 个种子存活步数：`23998, 23998, 23999, 23999, 23995, 23989, 23999, 23989, 23998, 23980`
- 当前路线4回放：`route3/route4_replay/route4_seed607.html`（5.5 MB，3000 帧，seed 607，录制 587 秒）

路线4当前代理的定位应诚实写成“**教师调度 + Opening BC 的自定义混合策略**”，不能声称已经完成端到端 BC 或 Manager DAPG。HomeShaft/HuntLine 的 BC 头已训练并离线评估（准确率分别约 91.1% / 100%），但本轮 live agent 只替换了 Opening；这是下一步最明确的扩展点。

### 4.2 关键消融：teacher-only

在相同 10 个种子、`action_repeat=1`、两个 worker 下，把 learned Opening BC 完全关闭后：

- teacher-only：中位存活 **23,998**，survival ≥ 23800 为 **10/10**
- learned Opening BC：中位存活 **23,998**，survival ≥ 23800 为 **10/10**

**结论：本轮 live 结果中 Opening BC 没有带来可测量的提升。**  
这并不否定离线 BC 头本身，但它说明当前路线4的 10/10 存活主要来自教师/规则栈，而不是已经证明的 learned component。后续必须把 HomeShaft/HuntLine BC 接入 live 控制，或补 Manager BC/DAPG，才能给出更强的“学习组件贡献”证据。

## 4.1 三基线参考（已有路线4历史结果）

| 策略 | 中位存活步数 | survival >= 23800 |
|---|---:|---:|
| noop | 17,949.5 | 1/10 |
| daytime | 17,356.0 | 1/10 |
| random_macro | 23,177.5 | 5/10 |
| 路线4历史提交 | 23,963.5 | 9/10 |
| 路线4 本次24-map混合BC | **23,998** | **10/10** |
| 路线4 teacher-only 消融 | 23,998 | 10/10 |
| 路线3官方检查点（本次对照） | 23,987 | 8/10 |

历史路线4的三基线和旧策略结果来自 `project/AI_homework/.../results`，权重与当前 24-map 混合BC不同，报告应把两者分开。

## 5. Manager / DAPG 的设计设想的边界

长期架构可设计为：

```text
上层 Manager：explore / wood / craft / tools / hunt / eat / mine / night / shelter
        ↓ 选项
底层 BC：Opening / HomeShaft / HuntLine
        ↓
安全、YOLO 感知、导航规则
```

但当前数据没有 Manager 的阶段标签，也没有 eat/shelter/craft 的动作标签；因此：

- 当前 24 张数据只能训练三个低层头；
- Manager 暂时只能规则化；
- Manager BC/DAPG 需要新增采集 Manager 标签、定义选项动作空间、奖励和在线 rollout；
- 没有完成这些之前，不能把 Manager DAPG 写进结果声称。

## 6. 结论与限制

1. 路线4本次与 teacher-only 消融均为 10/10、中位 23,998；当前 live agent 的强存活结果**主要归因于教师/规则栈**，Opening BC 的贡献尚未被证明。
2. 路线4当前结果比路线3官方检查点好（10/10 vs 8/10），因此保留路线4；不迁移 24 张自定义地图到路线3。
3. 路线3检查点不完整、超预算，且路由与路线4不同；严格的路线3最终结果仍需重新跑完整训练+预算。
4. 当前 BC 的 Shaft macro recall 仍只有 0.68；它没有 DAgger，也没有在线纠错。
5. 当前架构是部分分层，不是完整端到端；Manager DAPG 是后续工作，不应提前宣称完成。
5. Git 管理：所有小型专家数据、训练/评测代码、结果 JSON 在 `feature/expert-bc`；权重、原始帧和大运行目录不入 Git。
