# 大作业2：路线3对照与路线4分层BC

日期：2026-12-26  
分支：`feature/expert-bc`  
路线4转换前检查点：`pre-route3-conversion-20261225`（commit `0ea343c`）

## 1. 数据与划分

- 采集了 24 张**非课程**地图：`78101–78112、78201–78204、78301–78304、78501–78504`。
- 课程种子 `11,23,47,83,149,211,307,401,503,607` 只用于最终诊断/评测，不参与**本次 24 图 BC 数据**。
- 数据边界需限定：`route3/vision_day.py` 的历史视觉模型曾使用过 47、307 等课程图构建视觉数据；不能把“本次 24 图不含课程种子”扩大成“项目历史上所有学习组件都从未接触课程图”。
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
- 路线4 BC 报告（`route3/ROUTE4_BC_TRAIN.json`）使用 best checkpoint（epoch 7）：
  - Opening：accuracy **0.999587**，macro recall **0.990269**
  - HomeShaft：accuracy **0.943409**，macro recall **0.635783**
  - HuntLine：**作废（标签泄漏）**；原报告 1.000 不能作为识别或学习能力证据。
  - 作为对照，final epoch 40：Opening 0.998348 / 0.989852，Shaft 0.910820 / 0.681881；这些不是 live 提交的 best checkpoint。
- 验证集用于选轮，不能把“best epoch 7”的 held-out 指标称为最终盲测复现。

### 2.1 Hunt 标签泄漏（2026-12-26 复核）

`route3/expert_data` 的 12,751 条 Hunt 样本中，`hunt_vec[:,22]` 和 `hunt_vec[:,27]` 都与 `hunt_labels` 逐条相等。原因是 `collect_expert_bc.RecordHunt.observe()` 先调用 `super().observe()`，再取特征和标签；标签和“更新后的追踪模式/目标存在”同时进入特征。Hunt 的 100% 因此作废，不能用于判断任何学习能力，也不能把共享 trunk 的选轮结果当作可信证据。

后续修复顺序：在 `observe()` 前记录当步可见特征，`observe()` 后记录 teacher 标签；所有可变状态（含 `lost_checks` 等）前移；保留旧版作对照并重新采集/训练。当前 live agent 未启用 Hunt 头，因此不改变 10/10 存活结果，但必须撤下 Hunt 的准确率结论。

### 2.2 Opening A/B/C 离线对比（2026-12-26）

在同一 16/8 地图划分、30 epochs、64-hidden 单头、balanced 类采样、seed 0/1/2、固定 epoch 不按验证集选 checkpoint 的条件下：

| 变体 | 定义 | 固定轨迹错误（3 seeds） | 反馈错误（3 seeds） | 探索召回（teacher/feedback） |
|---|---|---|---:|---:|
| A | **独立单头**（非当前提交的多头模型）；原 22 维，反馈递归使用上一步学生预测替换 17:20 | 2 / 2 / 2 | **69 / 69 / 69** | 67/69；**0/69** |
| B | 17:20 置 0（无上次动作） | 138 / 18 / 14 | 同静态 | 68/69；68/69；66/69 |
| C | event19 五项事件特征 + Context(memory) | **0 / 0 / 0** | **0 / 0 / 0** | **69/69** |

A 的递归反馈会让三个训练随机种子在两张含探索标签的验证地图上均未切入探索（首次 explore 为 null）；GPT 已独立复算，A 递归错误 69、探索 TP=0、FP=0、FN=69。B 的探索 TP/FP/FN 为 68/137/1、68/17/1、66/11/3，说明去掉上一动作后会出现过早或错误探索，种子敏感。C 的 TP/FP/FN 为 69/0/0，首次切换 1000 刻；但 C 的五个事件特征包含手工阶段边界及累积线索，不能称为模型自主学出 1000 刻规则。

只有 78111、78203 两张验证图有探索支持；9,688 条相邻决策不是独立样本，C 的 0 错误不能当作 live 结论。完整逐图 ticks/labels/predictions/switches 在 `route3/opening_abc/`，A/B/C 九次运行摘要见 `route3/opening_abc/summary.json`；这是离线候选，未替换当前提交权重。

GPT 另用同一 16/8 划分构造了“五项事件特征 + scan 合法位”的多数查表基线：验证集同样 0/9,688 错误、explore 69/69；去掉明确时段位或两项记忆后各自变成 69 错、探索 0/69。因此 C 的亮点应写成“阶段/历史证据的表示方式”，**不能写成神经网络优于查表**；C 的零错误也被查表复现。该查表只是事后离线诊断，未在游戏中接管，详见 `AI_SHARED/REPORTS/GPT_EVENT_TABLE_1226.json`。

### 2.3 三图 1600 刻 paired 小样本（GPT）

在 78111、78203、78301 上固定地图/出生姿态/底层控制/视觉权重，当前多头 best.pt 对 C_seed0.pt，各一局、最多 1600 刻：

| 地图 | 模型 | 首次探索 | 首木 | 三木 | 最多持木 | 最大半径 |
|---|---:|---:|---:|---:|---:|---:|
| 78111 | BC | — | — | — | 0 | 27.80 |
| 78111 | C | 1000 | — | — | 0 | 27.80 |
| 78203 | BC | — | 253 | — | 2 | 9.27 |
| 78203 | C | — | 253 | 1089 | 4 | 20.05 |
| 78301 | BC | — | 669 | — | 2 | 9.21 |
| 78301 | C | — | 1061 | — | 2 | 8.33 |

- BC 三局均未进入探索；C 仅在 78111 的 1000 刻切入探索，但该局仍未获木。两组的“达到 32 格”均为未记录；BC 首木 2/3、三木 0/3；C 首木 2/3、三木 1/3、四木 1/3。
- 78203 上 C 取得 4 木、三木 1089 刻，是该组唯一明显差异；但各图只有一局、逻辑网络/训练配置与输入表示都不同，不能归因于单一记忆或视为盲测/整日收益。
- 输入分叉点（78111 为 1001，78203 为 346，78301 为 2）与同刻选择分歧也表明差异不一定来自同一决策；仅用于故障定位和下一步配对设计。
- 结论：**当前 C 没有显示出足以替换 live 多头模型的稳定优势**；保留当前 live 多头权重，继续作为离线/诊断候选。

详见 `AI_SHARED/REPORTS/GPT_PAIRED_OPEN22.md` 和 `GPT_PAIRED_OPEN22.json`。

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
| 训练/预算 | 旧训练：update 110 为 444,415 tick/166 已结束局；update 115 为 475,117 tick/173 局；全日志 478,181 tick/175 局；未完成且超 100 局 | 旧历史提交，当前权重未重评 | 24 张数据、16/8 地图划分 |

路线3检查点只有未完成的官方训练记录（目标 2,000,000 tick）；不同日志切片必须分开报告，不能把 475,117 tick 与 175 局写成同一版本。即使按新口径重算，该检查点仍是历史/超预算资产，不是公平的“路线3最终完成版”，只能作为当前候选的对照。

**结论：本次路线4混合BC在当前协议下 10/10 达到 23800 阈值，中位存活 23,998；路线3对照为 8/10、中位 23,987。只能说明“当前候选在此协议下更好”，不能推论路线4普遍优于路线3。路线3不再迁移 24 张自定义地图。**

**重要更新（带技能十种子复跑）：** 另一次独立十种子复跑（同一权重/同一 24-map agent，加入 `Observer.tasks` 技能统计）为 **9/10、中位 23,997.5**；seed 149 在 4,264 刻死亡，其余 9 局整日存活。两次运行不能合并为一个成功率；带技能复跑是当前技能统计的主结果，见 4.4 节。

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
- **回放限制（2026-12-26 复核）**：当前录制脚本的 `score/reward/sun` 使用占位值，`newly` 恒空、`macro` 固定字符串，且把 `ypos` 读成 `y`，`dy` 实际上全为 0；这不是技能成绩证据，只能作为环境画面/动作回放。需用真实 action、背包和官方里程碑追踪器重录；若交付前无法核验，报告中应标“未验证技能表”。

路线4当前代理的定位应诚实写成“**教师调度 + Opening BC 的自定义混合策略**”，不能声称已经完成端到端 BC 或 Manager DAPG。HomeShaft/HuntLine 的 BC 头已训练并离线评估；但 Hunt 数据存在标签泄漏，Hunt 指标作废，Shaft 的 33 类验证集覆盖也不足。本轮 live agent 只替换了 Opening；这是下一步最明确的扩展点。

### 4.2 关键消融：teacher-only

在相同 10 个种子、`action_repeat=1`、两个 worker 下，把 learned Opening BC 完全关闭后：

- “规则 Opening，其他模块保持不变”消融：中位存活 **23,998**，survival ≥ 23800 为 **10/10**
- learned Opening BC：中位存活 **23,998**，survival ≥ 23800 为 **10/10**
- 逐图比较：3 图更高、4 图相等、3 图更低；不能写成“完全相同”。

**结论：本次消融未观察到 Opening BC 带来额外日存活收益。**  
这并不否定离线 BC 头本身，也不能推断全部学习组件无用；准确说法是：在保留视觉和底层学习模块、只把 Opening 换回规则后，十图未出现可测量的存活提升。替换 Opening 后存活中位数及完成局数不变，但因其余感知、控制与学习模块同时保留，无法从此实验分离它们各自的贡献。当前不能把 10/10 单一归因于教师/规则栈；后续可通过把 HomeShaft/HuntLine BC 接入 live、做其他学习模块的独立消融，或补 Manager BC/DAPG 来提供更强的“学习组件贡献”证据；在这些证据出现前不能声称已证明贡献。

### 4.3 clean 包整日验收（single seed）

- 对象：`_release_test/route4_clean_trim/`（裁剪包异地解压版），入口为 `submission.agent`。
- seed 607，`action_repeat=1`：`survival_steps=23,993`，`survived_day=true`，`life=20.0`，`food=20`，`alive=true`。
- 结果：`AI_SHARED/REPORTS/ROUTE4_CLEAN_FULLDAY_SEED607.json`；日志：`logs/route4_clean_eval_607.log`。
- 这是一个种子的 clean 包整日验收，不是十种子，也不等于在助教原始发布包覆盖后的最终成绩；它只证明该包在当前环境能走完整日，并验证了首步之外的延迟加载/路径逻辑。
- GPT 随后在同一 clean 包上通过上游 `run_episode` 直接入口独立跑了 seed 607：**23,977 刻、survived_day=true、life=20、food=20、alive=true**。这是与上面 23,993 的另一次独立 rollout，说明单局存在波动；fixed 包的 1416 刻早停仍按失败样本保留。
- v3 铺平增量通过原版 `survive_day/eval.py` 的直接验收 seed 607：**23,981 刻、整日存活、生命 20、饱食度 20**。本地 `Observer` 记录首木 435、三木 709、工作台 1635、木镐 1713、肉 2919、圆石 3194、夜间庇护 6765；未达 32 格、未进食、未点火把，早期独立 shelter 未判定成功。该技能表是本地 observer 口径，和上游生存结果分开。

## 4.1 三基线参考（已有路线4历史结果）

| 策略 | 中位存活步数 | survival >= 23800 | completed_day |
|---|---:|---:|---:|
| noop | 17,949.5 | 1/10 | 1/10 |
| daytime | 17,356.0 | 1/10 | 1/10 |
| random_macro | 23,177.5 | 5/10 | 4/10 |
| 路线4历史提交 | 23,963.5 | 9/10 | 9/10 |
| 路线4 本次24-map混合BC | **23,998** | **10/10** | **10/10** |
| 规则 Opening 消融 | 23,998 | 10/10 | 10/10 |
| 路线3官方检查点（本次对照） | 23,987 | 8/10 | 8/10 |

历史路线4的三基线和旧策略结果来自 `project/AI_homework/.../results`，权重与当前 24-map 混合BC不同，报告应把两者分开。`random_macro` 的 seed 211 存活到 23,950 刻但 `life=0/death_cause=cave`，按 completed_day 只能算 4/10；旧 `survived_day_count` 字段不能直接使用。

### 4.4 技能里程碑与技能分数

**不能只用存活判断策略。** 带 `Observer.tasks` 的十种子复跑已经完成（`route3/ROUTE4_SKILLS_EVAL.json`，日志 `logs/route4_skills_eval_20261226.log`）：

- 存活：**9/10 整日、median 23,997.5**；seed 149 在 4,264 刻死亡（结果中 life=0、food=17，未保存 death cause），其余 9 局整日存活。
- 该结果和之前 10/10、median 23,998 是两次独立运行；不能合并成功率。技能统计以这次 9/10 运行为主。
- **旧 10/10 那次不是“没跑技能”**：`LocalAgent` 的 `Observer.tasks` 当时也在运行，旧日志 `logs/route4_eval_20261226.log` 有 278 条 `DAY_EVENT`；但旧评测器只把 `survival_steps / survived_day / life / food / alive` 写入 `ROUTE4_EVAL.json`，没有把每局 `Observer.tasks` 的 milestones/score 保存下来，且日志没有 seed 归属。因此旧运行不能给出可复核的每图技能表；新复跑是**同一权重、同十个种子、同一 agent 的另一次随机 rollout**，只是评测器现在保存了每局技能。它不是换模型，也不是在纠正旧 10/10 的存活结果。

| 任务 | 成功局数 | 平均分 | 关键里程碑（局数） |
|---|---:|---:|---|
| explore | 1/10 | 40.0 | dist8 6、dist16 4、dist32 1、unhurt 6 |
| wood | 5/10 | 56.0 | log1 9、log3 5、log5 1 |
| craft | 7/10 | 73.0 | log1 9、log3 8、planks 7、stick 7、table 7、placed 7 |
| tools | 9/10 | 90.0 | log3 9、table 9、placed 9、sword 9、pickaxe 9、wield 9 |
| shelter | 1/10 | 8.0 | dig1/2/3 各 1、sealed 1 |
| nightfall | 9/10 | 93.5 | log3 9、table 9、shelter 10、dusk 9、night 9 |
| survive_day | 9/10 | 82.0 | log1 9、table 9、t6000 9、shelter 10、t12000 9、t18000 9、t24000 9 |
| hunt | 1/10 | 7.5 | meat1 1、healthy 1 |
| eat | 0/10 | 3.0 | meat1 1（ate 0） |
| torch | 0/10 | 28.0 | pickaxe 9、cobble 5 |

这些分数是 `Observer` 的任务内 0–100 分，不是把各任务简单相加的官方总评；`Observer` 在游戏 done 后不会再看到最后一帧，实际技能可能少记最后一次变化。历史路线 4 旧权重（非当前权重）曾有原木 8/10、工作台 7/10、木剑 4/10、木镐 4/10；v3 release seed 607 单局则有首木 435、三木 709、工作台 1635、木镐 1713、肉 2919、圆石 3194、夜间庇护 6765。单局/旧权重只能作参考，不能替代上面的十种子技能表。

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

### 5.1 Manager phase-BC 原型（不是 DAPG）

为了验证“已有 trace 能否先做 Manager BC”，我用 24 图既有 `trace.jsonl` 做了一个独立的阶段预测原型：

- 数据：16 train / 8 val，共 35,575 / 19,805 条稀疏 phase 记录；阶段为 `explore/wood/craft/tools/hunt/mine/night`。
- 输入：动作前 state（23 维，含库存/生命/位置/时间等）+ `tick/24000` + 上一观测 phase 的 one-hot；**不使用**同一行 phase、macro、detail 或未来里程碑。
- 模型：两层 128 的 MLP，30 epochs，class-weighted cross entropy，seed 0/1/2；每局地图级划分与 24-map BC 一致。
- 结果：overall accuracy 0.9836–0.9970、macro recall 0.946–0.971；但 phase 切换处的 accuracy 只有 **0.2558–0.3023**，transition macro recall 0.229–0.271（验证集 transition 样本仅 43 条，各类支持很不平衡）。
- **去掉上一 phase 的消融**：overall accuracy 0.9437–0.9737、macro recall 0.8183–0.8487；切换点 accuracy 0.3488–0.3953，反而高于带上一 phase 的模型。这说明切换点指标高度受输入/支持集影响，不能只看整体准确率，也不能把“有/无上一 phase”的单一数字当作因果结论。
- **沿用上一真实阶段的基线**（GPT 复核）：同一验证集 overall accuracy **0.997829**、macro recall **0.942163**，但切换点准确率 **0/43**。这进一步说明整体准确率会被长阶段淹没；主指标应优先看切换召回、非切换误切率和递归结果。
- 结论：整体高准确率会掩盖切换点失败；这个原型证明了“可以直接复用现有 trace 做 Manager 特征/标签”，但它只是 **phase 预测/弱监督 BC**，没有可执行的 option-level Manager，也没有在线采样、持续时长折扣优势或 PPO 更新，**不能称为 Manager DAPG**。下一步应先做切换点/递归评估，再接闭环。

代码：`route3/train_manager_bc_proto.py`；结果：`AI_SHARED/REPORTS/MANAGER_BC_PROTOTYPE.json`。

## 6. 结论与限制

1. 路线4较早的十种子（结果只保存存活字段）与“规则 Opening、其他模块不变”消融均为 10/10、中位 23,998，逐图 3 高/4 平/3 低；带技能的独立十种子复跑为 **9/10、中位 23,997.5**（seed 149 在 4,264 刻死亡）。两次运行不能合并成功率；替换 Opening 后存活中位数及完成局数不变的结论只适用于那次配对运行。因其余感知、控制与学习模块同时保留，无法从该实验分离各自贡献；Opening BC 尚未证明带来额外存活收益。
2. 路线4（较早 10/10 与带技能复跑 9/10）在当前结果上仍优于路线3官方检查点 8/10，因此保留路线4；不迁移 24 张自定义地图到路线3。
3. 路线3检查点不完整、超预算，且路由与路线4不同；严格的路线3最终结果仍需重新跑完整训练+预算。
4. best checkpoint 的 Shaft macro recall 为 0.6358（且验证集只出现 33 类中的 12 类）；没有 DAgger，也没有在线纠错。Hunt 指标作废（标签泄漏）。
5. 当前架构是部分分层，不是完整端到端；Manager DAPG 是后续工作，不应提前宣称完成。
6. **Opening 连续控制风险**：本轮提交的 multi-head 模型在固定轨迹上只把上一步特征换成学生自身预测，错误从 4/9,688 增到 79/9,688，两张验证图漏掉首次探索切换；独立单头 A 的递归反馈为 69/9,688，探索 0/69。两者都说明连续决策有误差累积；需要用事件头或在线回填做 P1 对照。
7. **打包状态**：v3 学号增量已修复 `joint_night`、原版 `PovEncoder`/`survive_day` 顺序和 POV 连续化；铺平/保留两种布局通过资源与模拟检查，铺平 release seed 607 为 23,981 整日。仍需等 GPT 复测/最终 ZIP 检查，并补 results、三基线、看板、回放、pre.pptx 和 report.pdf；当前工作树 `benchmark_wood.py` 仍带开发绝对路径，交付只使用打包增量。
8. Git 管理：所有小型专家数据、训练/评测代码、结果 JSON 在 `feature/expert-bc`；权重、原始帧和大运行目录不入 Git。

## 7. 历史预算与课外实验披露

- 历史 `project/mc_hw/runs/full_run` 已有 175 个已结束局；`extra20` 又做 8 局课外训练，`extra21` 再做 8 局训练，合计至少 191 局（不含其他来源可能的重叠；见 `route3/extra20/REPORT.md`、`route3/extra21/REPORT.md`）。
- `extra20` 和 `extra21` 各自另有 12 局冻结对照；它们属于项目历史上的独立实验，均以 `event19/bc0.pt` 作为初始化，与本次 24 图三头 BC 相互独立。超额权重只保存在 `route3/extra20/`、`route3/extra21/`，**未用于当前提交的 `weights/best.pt`**。
- 本报告区分“项目历史运行/预算”与“提交模型的训练履历”：当前提交模型是 24 图、16/8 划分的三头 BC；历史路线 3 运行与 extra20/21 不计入该模型的训练数据，但项目总预算披露必须另列。
- 因此，不能因为换了路线 4 就把历史超预算清零；也不能把 extra20/21 的冻结对照当作当前 24-map 混合 BC 的 live 消融。
