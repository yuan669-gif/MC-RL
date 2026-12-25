# YOLO 02 A/B 训练与 TEST 最终验证报告（2026-12-18）

> **状态**：正式 A/B 训练已完成（训练日志 `EXIT 0`，A→B 单进程串行）；CAL-only 阈值和 CAL-best epoch 在 [FROZEN_SELECTION.json](FROZEN_SELECTION.json) 中冻结后才运行 TEST；本报告所有 TEST 数字均来自该冻结配置，**没有用 TEST 反选阈值、epoch 或类别**。没有接入 DAPG，没有运行课程 10 图测试，没有修改生存流程，没有覆盖 YOLO 01 权重。

## 1. 结论摘要

- **固定第 40 轮主对照**：B 比 A 猎物召回更高（总 229/624=36.7% vs 181/624=29.0%；本地 42.6% vs 34.2%），物种 top-1 更高（64.5% vs 62.7%），AUROC/AP 略高（0.9252/0.9236 vs 0.9187/0.9205），定位 IoU≥0.5 基本持平（92.2% vs 92.6%，A 高 0.45 个百分点）。
- **安全相关**：固定第 40 轮中，A_final **0/114 wolf 误放行**、B_final **1/114**（0.88%）；两者背景误报均为 **0/922**。B_final 的 1 个 wolf 误放行来自 hit wolf 序列 `9414:073:hit:wolf`，被猎物目标分数判过但在六类头上判成 pig；A_final 无 wolf 误放行，但召回更低。
- **CAL-best 补充权重**：A_cal_best epoch 12 / cut 0.64 的 TEST 召回 43.6%，但 wolf 误放行 3/114；B_cal_best epoch 14 / cut 0.56 的 TEST 召回 55.0%，但 wolf 误放行 6/114。两者都不如固定第 40 轮符合安全约束；**不把 CAL-best 当作主模型**。
- **公开 heldout 外部检查显著弱于本地受控图**：B_final 的公开测试猎物召回 9/107=8.4%，top-1 36.0%；A_final 4/107=3.7%，top-1 33.9%。公开 TEST 使用同 split 的 sprite-on-background 单对象合成和背景-only 帧，不是完整自然游戏帧；主判断仍以本地 9414/9415 为准。
- **不能据此直接部署**：当前帧 wolf 仍会被误判为猎物（B_final hit-wolf 1 个；CAL-best 更多），其他类/公开域分类也弱。控制器必须保留 wolf 排除/当前帧闸门和近距确认；本次结果不支持用单一 YOLO 分数替换安全逻辑。

## 2. 训练、数据和冻结规则

### 2.1 训练配置

| 项目 | 值 |
|---|---|
| 数据 | 修复后的六类数据；训练 split 3509 个对象 / 1839 张背景（公开 train 场景 0–6、旧 YOLO 01 训练图、新 9410/9411/9420） |
| 类别 | `cow, pig, sheep, chicken, wolf, other`；prey = 前四类 |
| 数据修复 | [DATA_FIX.md](../yolo_02_prep/DATA_FIX.md)：原始 box bug 1171/2381 个；修复版存储框/掩膜不一致 0；rabbit 排除、mooshroom→cow、moving 按序列降重 |
| A | 六类 YOLO；237,854 参数 |
| B | 同一网络 + 独立猎物/非猎物 aux 头（每尺度一个 1×1 分支）；237,960 参数；λ=0.5 |
| 预算 | 40 epochs × 120 steps × batch 16 = 76,800 图像/臂；A→B 单进程串行 |
| 优化 | AdamW lr 2e-3, wd 5e-4, OneCycle pct_start .08, grad clip 10；CPU 2 threads |
| 初始化 | 从零；A/B 公共层初始权重逐张量相同；A 的初始 state 复制到 B；只有 B 的 aux 分支另行初始化 |
| 数据顺序/增强 | 两臂使用同一 sampler、同一 `(seed=20261217, epoch, step)` 生成的 batch；相同增强；同数据同预算 |
| 训练时间 | 2026-12-17 22:18 启动 A，22:32 完成 B；日志 `logs/hunt_yolo_02_ab.log`，`EXIT 0`；`RUN_COMPLETE.json` |

### 2.2 CAL 选择结果

预注册规则：仅使用 CAL（本地 9412/9413 + 公开 scene 8 固定评估）在 target-score NMS 候选上扫阈值；**先要求 wolf 误放行=0 且背景帧误报率≤1%**，再最大化 prey recall；同 recall 取较低阈值。最佳 epoch 取可行轮次中 recall 最高者，平局按较低背景误报、较低 wolf 误报、较晚 epoch。TEST 不参与下列选择。

| 配置 | arm | epoch | cut | CAL prey | CAL wolfFP | CAL bgFP | CAL otherFP |
|---|---|---:|---:|---:|---:|---:|---:|
| A_final | A | 40 | 0.84 | 115/594 | 0/152 | 0/821 | 3/329 |
| A_cal_best | A | 12 | 0.64 | 252/594 | 0/152 | 2/821 | 6/329 |
| B_final | B | 40 | 0.76 | 231/594 | 0/152 | 0/821 | 8/329 |
| B_cal_best | B | 14 | 0.56 | 305/594 | 0/152 | 1/821 | 20/329 |

- `FROZEN_SELECTION.json` 冻结时间 `2026-12-18 15:51:48`，记录权重 SHA-256 和阈值；之后才加载 TEST。
- 固定第 40 轮做主对照；CAL-best 只作保存/补充分析。

### 2.3 TEST 数据

- 总 TEST：**2221 帧、1313 个对象、922 张背景图**。
- 本地：9414/9415 动物图 648 个对象；9423/9424 连续困难背景 720 帧。
- 公开：测试 scenes 7/9 的 665 个对象、202 张背景（每个 sprite 贴到同 split 背景上的单对象合成图 + 背景-only 帧；不是完整自然场景）。
- 对象类别：cow 144、pig 147、sheep 240、chicken 93、wolf 114、other 575；prey 共 624。
- 所有 box/mask 检查、类别排除、split 划分见 [fixed_data_manifest.json](../yolo_02_prep/fixed_data_manifest.json)、[box_validation.json](../yolo_02_prep/box_validation.json)。

## 3. TEST 评估定义

- **定位**：objectness/类无关 NMS（objectness≥0.05、top64、类无关 NMS 0.45、每图最多 16 框）；对每个 GT 对象计算候选框最大 IoU、center-hit 和 IoU≥0.5。该统计不使用猎物阈值。
- **分类**：在定位成功（最佳 IoU≥0.5）的对象上，用对应候选的六类 top-1；报告类别 precision/recall/F1、6×6 混淆和 macro-F1（分母为定位成功对象）。
- **猎物判断**：A 的 target score = objectness × 四类猎物概率和；B = objectness × sigmoid(aux prey logit)。用 target-score NMS 候选（同样的最小值/ top64 / NMS）/ 每图 16 上限；每个 GT 对象取“中心在 GT 框内”的候选最高 target score，与冻结 cut 比较。报告每类 prey recall、wolf/other 误放行、背景假目标。
- **背景误报**：背景-only 帧只要有 target-score 候选 ≥ cut 即算该帧误报；按 terrain band、map、sequence 报告。
- **TEST 不参与选择**；报告中的 A_final/B_final 是主对照，A_cal_best/B_cal_best 是补充结果。

## 4. 固定第 40 轮主对照结果

### 4.1 整体

| 配置 | cut | 定位 center-hit | 定位 IoU50 | 物种 top1 | macro-F1 | prey recall | wolf FP | other FP | 背景 FP | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_final | 0.84 | 98.5% | 92.6% | 62.7% | 0.6488 | 181/624=29.0% | 0/114 | 1/575 | 0/922 | 0.9187 | 0.9205 |
| B_final | 0.76 | 98.3% | 92.2% | 64.5% | 0.6650 | 229/624=36.7% | 1/114 | 5/575 | 0/922 | 0.9252 | 0.9236 |

- 定位中心误差中位数（全部对象）：A_final 0.966 px、B_final 1.034 px。
- 在 AUC/AP 上 B 略优；在零 wolf 指标上 A_final 更安全（0/114 vs 1/114）。

### 4.2 本地控制域 vs 公开 heldout

| 配置 | 来源 | 对象 | 背景帧 | 定位 IoU50 | 物种 top1 | macro-F1 | prey recall | wolf FP | other FP | 背景 FP | AUROC / AP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A_final | 本地 9414/9415 + 9423/9424 | 648 | 720 | 99.4% | 88.2% | 0.8597 | 177/517=34.2% | 0/103 | 0/28 | 0/720 | 0.9364 / 0.9820 |
| B_final | 本地 9414/9415 + 9423/9424 | 648 | 720 | 98.9% | 89.7% | 0.8512 | 220/517=42.6% | 1/103 | 0/28 | 0/720 | 0.9401 / 0.9823 |
| A_final | 公开 scenes 7/9 | 665 | 202 | 86.0% | 33.9% | 0.2877 | 4/107=3.7% | 0/11 | 1/547 | 0/202 | 0.7638 / 0.4316 |
| B_final | 公开 scenes 7/9 | 665 | 202 | 85.6% | 36.0% | 0.3020 | 9/107=8.4% | 0/11 | 5/547 | 0/202 | 0.7762 / 0.4463 |

本地分类 top-1 约 88–90%，公开 heldout 只有约 34–36%；公开域 AP 也明显低。公开 heldout 的合成评估只作外部检查，**不作为部署结论**。

### 4.3 按地图

本地动物图、连续背景图与公开 heldout 分开列出。无对象的地图（9423/9424）只列背景误报。

| 配置 | map | 对象 | wolf 数 | 背景帧 | 定位 IoU50 | 物种 top1 | prey | wolf FP | other FP | 背景 FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_final | 9414 | 342 | 56 | 0 | 99.1% | 89.1% | 70/272 | 0 | 0/14 | — |
| B_final | 9414 | 342 | 56 | 0 | 99.1% | 88.8% | 98/272 | 1 | 0/14 | — |
| A_final | 9415 | 306 | 47 | 0 | 99.7% | 87.2% | 107/245 | 0 | 0/14 | — |
| B_final | 9415 | 306 | 47 | 0 | 98.7% | 90.7% | 122/245 | 0 | 0/14 | — |
| A_final | 9423 | 0 | 0 | 360 | — | — | — | — | — | 0/360 |
| B_final | 9423 | 0 | 0 | 360 | — | — | — | — | — | 0/360 |
| A_final | 9424 | 0 | 0 | 360 | — | — | — | — | — | 0/360 |
| B_final | 9424 | 0 | 0 | 360 | — | — | — | — | — | 0/360 |
| A_final | public:scene7 | 345 | 5 | 101 | 86.4% | 35.9% | 4/68 | 0 | 1/272 | 0/101 |
| B_final | public:scene7 | 345 | 5 | 101 | 84.4% | 38.1% | 5/68 | 0 | 2/272 | 0/101 |
| A_final | public:scene9 | 320 | 6 | 101 | 85.6% | 31.8% | 0/39 | 0 | 0/275 | 0/101 |
| B_final | public:scene9 | 320 | 6 | 101 | 86.9% | 33.8% | 4/39 | 0 | 3/275 | 0/101 |

### 4.4 定位（按类别；A/B_final）

| 类别 | GT | A center-hit | A IoU50 | B center-hit | B IoU50 |
|---|---:|---:|---:|---:|---:|
| cow | 144 | 100.0% | 99.3% | 100.0% | 98.6% |
| pig | 147 | 100.0% | 98.6% | 100.0% | 98.6% |
| sheep | 240 | 100.0% | 99.6% | 99.6% | 99.2% |
| chicken | 93 | 100.0% | 100.0% | 100.0% | 100.0% |
| wolf | 114 | 100.0% | 96.5% | 99.1% | 97.4% |
| other | 575 | 96.5% | 84.5% | 96.3% | 83.7% |

### 4.5 物种分类（定位成功对象；A/B_final）

| 类别 | GT | A 定位成功 | A precision | A recall | A F1 | B 定位成功 | B precision | B recall | B F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cow | 144 | 143 | 0.639 | 0.867 | 0.736 | 142 | 0.694 | 0.894 | 0.782 |
| pig | 147 | 145 | 0.751 | 0.897 | 0.818 | 145 | 0.694 | 0.938 | 0.798 |
| sheep | 240 | 239 | 0.814 | 0.808 | 0.811 | 238 | 0.823 | 0.861 | 0.842 |
| chicken | 93 | 93 | 0.556 | 0.796 | 0.655 | 93 | 0.611 | 0.742 | 0.670 |
| wolf | 114 | 110 | 0.261 | 0.727 | 0.384 | 111 | 0.280 | 0.757 | 0.409 |
| other | 575 | 486 | 0.936 | 0.331 | 0.489 | 481 | 0.941 | 0.331 | 0.489 |

A_final top-1 = 62.7%（762/1216 定位成功对象），macro-F1 0.6488；B_final top-1 = 64.5%（780/1210），macro-F1 0.6650。**wolf 和 other 的 precision/recall 低**：A_final wolf 有 14 个被报成 pig；B_final 有 17 个 wolf 被报成 pig；other 有大量被报成 wolf/pig 的情况。

**混淆矩阵（行=true，列=pred；仅统计最佳 IoU≥0.5 的定位对象）**

A_final：

| true\pred | cow | pig | sheep | chicken | wolf | other |
|---|---:|---:|---:|---:|---:|---:|
| cow | 124 | 4 | 6 | 1 | 5 | 3 |
| pig | 2 | 130 | 6 | 4 | 3 | 0 |
| sheep | 11 | 4 | 193 | 3 | 26 | 2 |
| chicken | 1 | 5 | 0 | 74 | 12 | 1 |
| wolf | 2 | 14 | 0 | 9 | 80 | 5 |
| other | 54 | 16 | 32 | 42 | 181 | 161 |

B_final：

| true\pred | cow | pig | sheep | chicken | wolf | other |
|---|---:|---:|---:|---:|---:|---:|
| cow | 127 | 6 | 4 | 0 | 4 | 1 |
| pig | 1 | 136 | 0 | 2 | 6 | 0 |
| sheep | 6 | 4 | 205 | 2 | 15 | 6 |
| chicken | 1 | 8 | 5 | 69 | 9 | 1 |
| wolf | 1 | 17 | 0 | 7 | 84 | 2 |
| other | 47 | 25 | 35 | 33 | 182 | 159 |

### 4.6 猎物判断、wolf 误放行、背景误报

| 配置 | 指标 | 结果 |
|---|---|---:|
| A_final | prey recall | 181/624 = 29.0% |
| A_final | cow / pig / sheep / chicken | 52/144=36.1% / 47/147=32.0% / 63/240=26.3% / 19/93=20.4% |
| A_final | wolf 误放行 | **0/114 = 0.0%** |
| A_final | other 误判为猎物 | 1/575 = 0.17%（公开 other） |
| A_final | 背景帧误报 | **0/922 = 0.0%** |
| B_final | prey recall | 229/624 = 36.7% |
| B_final | cow / pig / sheep / chicken | 57/144=39.6% / 64/147=43.5% / 88/240=36.7% / 20/93=21.5% |
| B_final | wolf 误放行 | **1/114 = 0.88%** |
| B_final | other 误判为猎物 | 5/575 = 0.87%（全部为公开 other） |
| B_final | 背景帧误报 | **0/922 = 0.0%** |

- B_final 唯一的 TEST wolf 误放行为 `9414:073:hit:wolf`；A_final 无 wolf 误放行。B_final 该对象的 target score=0.7748，刚好超过冻结 cut 0.76，六类头预测为 pig；错误发生在 hit 受击 wolf，而不是普通/群体 wolf。
- **背景误报按地形**（A_final / B_final）：

| 背景组 | 帧数 | A_final 背景误报 | B_final 背景误报 |
|---|---:|---:|---:|
| hardbg_drop | 120 | 0 | 0 |
| hardbg_level | 120 | 0 | 0 |
| hardbg_flower | 120 | 0 | 0 |
| hardbg_birch | 120 | 0 | 0 |
| hardbg_stone | 120 | 0 | 0 |
| hardbg_hill | 120 | 0 | 0 |
| public_background | 202 | 0 | 0 |
| 合计 | 922 | **0** | **0** |

A_cal_best 另有 1 帧 birch 背景误报（`9423:006:hardbg:birch`，见 4.8 和第 5 节）；最终主对照 A_final/B_final 为 0。B_cal_best 主对照 TEST 背景误报为 0。
- 目标 AUROC/AP：A_final 总体 **0.9187 / 0.9205**（本地 0.9364 / 0.9820，公开 0.7638 / 0.4316）；B_final 总体 **0.9252 / 0.9236**（本地 0.9401 / 0.9823，公开 0.7762 / 0.4463）。

### 4.7 条件切片（A/B_final；对象按条件）

| 条件 | 对象 | A 定位 IoU50 | A top1 | A prey | A wolf FP | B 定位 IoU50 | B top1 | B prey | B wolf FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| normal_near | 40 | 100.0% | 95.0% | 12/32 | 0 | 100.0% | 92.5% | 13/32 | 0 |
| normal_far | 40 | 95.0% | 63.2% | 3/32 | 0 | 92.5% | 67.6% | 8/32 | 0 |
| close | 40 | 100.0% | 100.0% | 16/32 | 0 | 100.0% | 100.0% | 16/32 | 0 |
| hit | 180 | 100.0% | 83.9% | 50/144 | 0 | 100.0% | 85.6% | 74/144 | **1** |
| black_sheep | 8 | 100.0% | 62.5% | 3/8 | 0 | 100.0% | 75.0% | 2/8 | 0 |
| black_sheep_hit | 24 | 100.0% | 75.0% | 19/24 | 0 | 100.0% | 83.3% | 19/24 | 0 |
| group_wolf | 24 | 100.0% | 100.0% | — | 0 | 100.0% | 100.0% | — | 0 |
| other | 28 | 92.9% | 73.1% | — | 0 | 85.7% | 58.3% | — | 0 |
| moving | 264 | 100.0% | 94.3% | 74/245 | 0 | 100.0% | 96.6% | 88/245 | 0 |
| public_object | 665 | 86.0% | 33.9% | 4/107 | 0 | 85.6% | 36.0% | 9/107 | 0 |

- `black_sheep`/`black_sheep_hit` 均标注为 sheep；它们包含在 prey 统计中。
- `hit` 的对象含 144 个 prey 和 36 个 wolf；wolf 单列为误放行，不计入 prey 命中。
- 组 wolf（24 个对象）A/B 的六类 top-1 都是 100%，但普通/受击 wolf 分类仍弱；不能用 group wolf 的少数对象掩盖 hit-wolf 风险。

### 4.8 按序列

完整的四配置序列表：[test_eval/per_sequence_local.csv](test_eval/per_sequence_local.csv)（本地 9414/9415/9423/9424）和 [test_eval/per_sequence.csv](test_eval/per_sequence.csv)（含公开 heldout 的独立单图序列）。最终主对照的异常序列：

- **A_final**：无 wolf 误放行，无背景误报。
- **B_final**：只有 `9414:073:hit:wolf` 的 1 个 wolf 帧误放行；背景误报 0。
- **A_cal_best**（补充）：`9414:073:hit:wolf` 3 个 wolf target pass（0.706/0.732/0.745，均判成 pig）；`9423:006:hardbg:birch` 1 帧背景误报（0.7129）。
- **B_cal_best**（补充）：`9414:073:hit:wolf` 3 个、`9415:072:hit:wolf` 3 个 wolf target pass（0.636–0.710，均判成 pig）；背景误报 0。

## 5. CAL-best 补充权重（不是主对照）

| 配置 | arm | epoch | cut | 定位 center-hit | 定位 IoU50 | 物种 top1 | macro-F1 | prey recall | wolf FP | other FP | 背景 FP | AUROC / AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_cal_best | A | 12 | 0.64 | 97.1% | 86.6% | 50.5% | 0.5425 | 272/624=43.6% | 3/114 | 5/575 | 1/922 | 0.9271 / 0.9263 |
| B_cal_best | B | 14 | 0.56 | 97.7% | 86.5% | 47.4% | 0.4502 | 343/624=55.0% | 6/114 | 18/575 | 0/922 | 0.9096 / 0.8996 |

- CAL-best 是 CAL 安全约束下召回最高的轮次，但 TEST 上 wolf 误放行 3–6 个，且 B_cal_best 的分类 top-1 和 AUROC/AP 低于 B_final。**不将其作为主模型；本次不依据 TEST 重新选择。**
- 固定 epoch 40 与 CAL-best 的差异说明：CAL 安全包络下的早停会以 wolf 概率换召回，TEST 上没有复现为更安全；部署判断必须以主对照和安全检查为准。

## 6. 结论与建议

1. **固定第 40 轮主对照**下，B 的猎物召回和物种分类优于 A，但 wolf 误放行从 0 增至 1/114（hit-wolf，误判为 pig）；背景误报两者都是 0。A_final 是唯一主对照中 TEST wolf 误放行为 0 的配置。
2. **B 的 aux 头有收益但未解决安全核心**：B 在本地 prey recall（42.6% vs 34.2%）、总体召回、top-1、AUROC/AP 上更好，且组 wolf 不误放行；但 hit-wolf 仍会误放行，普通 wolf 分类 precision 只有 28%。需要 controller 的当前帧 wolf 排除/置信度门槛、近距确认和保持策略，不能直接用 YOLO 分数替代安全闸门。
3. **阈值偏高，召回偏低**：为满足 CAL 的零 wolf/≤1% 背景约束，A_final 的 cut=0.84 造成总体 prey recall 29.0%；B_final cut=0.76 为 36.7%。若降低 cut 提高召回，必须把 wolf/背景/其他误报作为硬约束重新评估；不能使用测试集反调。
4. **公开 heldout 跨版本域差显著**：本地受控图上定位高、分类约 88–90%，但公开 scenes 7/9 只有约 34–36% top-1 和 3.7–8.4% prey recall；公开 heldout 只能作外部检查。本地 `moving` 组远非强运动数据，本报告没有把它当作运动鲁棒性证据。
5. **数据限制仍存在**：本地掩膜来自 RGB 差分，不是实例分割金标准；group wolf/黑羊掩膜是近似；公开 heldout 是单对象合成，不是完整自然帧；本报告是离线测试，没有接入生存流程，也没有课程 10 图测试或 DAPG。

## 7. 文件

- 冻结选择：[FROZEN_SELECTION.json](FROZEN_SELECTION.json)
- 训练记录：[A/history.json](A/history.json)、[B/history.json](B/history.json)、[RUN_COMPLETE.json](RUN_COMPLETE.json)、[preflight.json](preflight.json)
- 权重：[A/A_final.pt](A/A_final.pt)、[A/A_cal_best.pt](A/A_cal_best.pt)、[B/B_final.pt](B/B_final.pt)、[B/B_cal_best.pt](B/B_cal_best.pt)；各 epoch 在 `A/epochs/`、`B/epochs/`
- TEST 结果：[test_eval/test_results.json](test_eval/test_results.json)、[test_eval/TEST_EVAL_COMPLETE.json](test_eval/TEST_EVAL_COMPLETE.json)
- 逐对象 / 背景表：[test_eval/objects.csv](test_eval/objects.csv)、[test_eval/backgrounds.csv](test_eval/backgrounds.csv)
- 汇总表：[test_eval/per_source.csv](test_eval/per_source.csv)、[test_eval/per_map.csv](test_eval/per_map.csv)、[test_eval/per_condition.csv](test_eval/per_condition.csv)、[test_eval/background_by_group.csv](test_eval/background_by_group.csv)、[test_eval/per_sequence.csv](test_eval/per_sequence.csv)、[test_eval/per_sequence_local.csv](test_eval/per_sequence_local.csv)
- 评估脚本：[eval_yolo02_test.py](../yolo_02_prep/eval_yolo02_test.py)
- 训练日志：[hunt_yolo_02_ab.log](../../../../logs/hunt_yolo_02_ab.log)
- 数据修复报告：[DATA_FIX.md](../yolo_02_prep/DATA_FIX.md)；六类数据报告：[REPORT.md](../yolo_02_prep/REPORT.md)

复现实测：加载 `FROZEN_SELECTION.json`，用 `test_eval_detailed()` 和冻结 cut 运行上述四个 checkpoint；脚本在测试前冻结，测试后没有修改阈值或 epoch。
