# YOLO 01 评分机制对照与受击羊审计（2026-12-17）

本轮按用户要求，只做冻结权重的离线实验、课程回放诊断和训练数据审计。没有修改 `candidate.pt` 或 `tiny_yolo.py`，没有启动 Minecraft/Java/Xvfb，没有训练或接入 DAPG。本轮新增的评分/审计输出都在本目录；上一份报告只按第 0 节追加更正。模型仍为 `yolo_01/candidate.pt`，SHA-256 `bd82715c85540b1885f92c498280f22e005b38096b12ee390c9c0dc7d0537cb3`，第 17 轮，门槛 0.40，5 个类别 `cow, pig, sheep, wolf, other`。开始前 C 盘约 8.4 GB 可用，未见训练/游戏进程。

> **关于鸡与狼**：当前 5 类权重没有鸡头，也没有任何本地 yolo_01 FIT/CAL/TEST 鸡标签，**在不重训、不改权重的约束下无法把“鸡”加进这个 YOLO 或为它评分**；本轮没有伪造一个随机鸡头。下面的方案 1/2/3 均是 `cow/pig/sheep` 三类目标版本。狼不是目标，不作为要求攻击的类别；但“狼是否会被误当猎物放行”仍是安全统计，见 83 诊断。鸡类别的下一步架构要求见第 7 节。

## 0. 对上一份报告的更正（先做）

上一份报告 [yolo_01_review/REPORT.md](../yolo_01_review/REPORT.md) 把“位置偏离”只按“最高分 ≥0.40、判成羊但未定位”统计，因此写成 0。复核后发现 `sheep_failures.csv` 有 5 帧 `top_localized=False`；它们都在低分失败中，且最高分都低于 0.40。正确的 2×2 拆分如下（对测试集 287 帧羊，方案 1、门槛 0.40）：

| 最高分 ≥0.40 | 最高分框定位到目标 | 未定位 | 合计 |
|---|---:|---:|---:|
| 是 | 226（其中类别=羊 206） | 0 | 226 |
| 否 | 56 | 5 | 61 |
| 合计 | 282 | 5 | 287 |

因此上一版的正确表述是：81 个严格失败 = 低分 61（56 定位 + 5 同时未定位）+ 错误物种但仍是猎物 20；**不存在“最高分已过 0.40 但定位错误”的帧**，但确实存在 5 帧低分与定位错误重叠。5 帧已写入 [localization_errors_5.csv](localization_errors_5.csv) 并画出 [localization_errors_5.png](localization_errors_5.png)；上一份报告顶部也已加更正说明。

## 1. 三类评分方案

对原始网络的每个 L1/L2 cell 读取：

- `obj = sigmoid(objectness)`
- `p = softmax([cow, pig, sheep, wolf, other])`
- 解码框仍为原始的 128×128 原生坐标；保持原始检测管线（最小分 0.05、NMS 前最多 64 个候选、类无关 NMS IoU 0.45、最多 16 个输出）。

| 方案 | 用于 NMS 和门槛的分数 | 物种判定 | 说明 |
|---|---|---|---|
| 1 | `obj × max(p)` | 五个类别 argmax；只有 argmax 是牛/猪/羊的框才算猎物（原始逻辑） | 复算确认与原 `detect` 输出一致；测试集 .40 下也复现原报告的牛 34、猪 35、羊 206、空背景 6、困难背景 3 |
| 2 | `obj × (p_cow + p_pig + p_sheep)` | 在三个猎物类内取 argmax（条件类别概率）；同时保留 5 类的原始概率 | NMS 仍为类无关，0.05/64/0.45/16 不变，只按新分数排序 |
| 3 | 与方案 2 相同 | 与方案 2 相同，外加单目标关联、短时丢失保持、非猎物冲突检查 | 本轮校准选出的关联阈值 0.25、保持窗口 6 ticks |

方案 3 的具体规则（原型，不修改旧控制器）：

- 新目标必须用方案 2 的分数 ≥0.40 获取；已有目标关联时，当前候选分数可降到 0.25。
- 关联：与上一目标框 IoU ≥0.10，或框中心距 ≤8 px；命中多个时优先 IoU、再考虑分数。
- 目标丢失后按最后一次检测的 tick 保持最多 6 ticks；超过后重新获取。整数 tick 直接使用原 trace 的 4 tick 决策间隔；CAL clip 是 3 tick 间隔。
- 非猎物冲突：候选的原始 argmax 是 wolf/other，或 `p_wolf + p_other ≥0.50` 时拒绝。
- 方案 3 在 CAL 上搜索了 `{0.20,0.25,0.30,0.35,0.40}` 关联阈值与 `{0,3,6,9,12}` ticks 保持窗口；非猎物阈值和空间关联阈值因 CAL 没有多目标/狼序列而固定，不按测试或课程调。由此看，方案 3 的参数并非全部独立可用 CAL 校准，尤其是非猎物阈值——这是本轮的明确限制。

### 校准集参数选择

选择准则（只用 CAL 9020/9220）：

`U2 = 牛定位召回、猪定位召回、正常羊定位召回、受击羊定位召回 四项的宏平均 - 1.5×普通背景 FP 率 - 困难背景 FP 率`

召回均指“最高分/最高方案分数候选定位命中且达到门槛”，不要求牛/猪/羊之间物种相同（正常羊和受击羊分开算一项）。这是为了回应用户对“目标存在”和“受击动物”的关注，避免把受击羊→猪直接算作完全漏检；它不是旧训练时使用的物种严格 utility。另保留旧式三物种 presence utility 供核对（见 [cal_sweep.csv](cal_sweep.csv)）。

| 方案 | CAL 选出门槛 | CAL 四组 presence（牛/猪/正常羊/受击羊） | 空背景 FP | 困难背景 FP | U2 |
|---|---:|---|---:|---:|---:|
| 1 | 0.32（见下注） | .944 / .941 / .890 / .781 | .038 | .034 | .7988 |
| 2 | 0.40 | .944 / .941 / .847 / .844 | .025 | .023 | .8340 |
| 3 | 方案 2 的 0.40 + 关联 0.25 / 保持 6 ticks | .944 / .941 / .958 / 1.000 | .025 | .023 | .9006 |

注：原训练已用 CAL 选过 0.40，但按本轮新 U2 重新选方案 1 时最优为 0.32。**为了只比较评分方式，主对照仍固定同一 0.40 门槛**；另在 3.2 节给出按 U2 各选门槛的结果，免得把“阈值变化”误归因给分数形式。详细网格见 [cal_sweep.csv](cal_sweep.csv)、[tracker_cal_grid.csv](tracker_cal_grid.csv)、[scheme_selection.json](scheme_selection.json)。方案 3 多项同分时取更短保持窗口、更高关联阈值。方案 1 固定 .40 的 U2 是 .7962；只按三物种 presence 的旧式 utility 在 .40 时是方案 1 .8740、方案 2 .8505，说明结论会随选择目标而变（见后文限制）。

“目标存在概率”严格来说不是校准概率，而是网络分数。下表是测试集中最高分/最高方案候选的**中位数**（不截断，方案 1/2 各自取自己的最高候选；受击羊的类别概率以 argmax 计算出的最大类概率也会随类别拆分而变化）：

| 测试组 | 方案 | obj 中位 | 最高分数中位 | P(cow) | P(pig) | P(sheep) | P(wolf) | P(other) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 正常羊（223） | 1 | .664 | .632 | .000 | .004 | .987 | .004 | .001 |
| 正常羊（223） | 2 | .670 | .647 | .000 | .004 | .987 | .004 | .001 |
| **受击羊（64）** | **1** | **.544** | **.420** | **.001** | **.618** | **.350** | **.003** | **.002** |
| **受击羊（64）** | **2** | **.544** | **.543** | **.002** | **.588** | **.373** | **.004** | **.002** |
| 近距（94） | 1 | .682 | .658 | .001 | .008 | .970 | .003 | .001 |
| 近距（94） | 2 | .682 | .677 | .001 | .008 | .970 | .003 | .001 |
| 普通背景（160） | 2 | .217 | .195 | .221 | .117 | .081 | .033 | .030 |
| 困难背景（352） | 2 | .228 | .169 | .093 | .085 | .293 | .101 | .090 |

受击羊的对象性（obj 中位 .544）并不比正常羊低很多；差的是类别概率被牛/猪/羊分摊，最高类只有 .618，而三个猎物类之和约 .96。方案 2 正是把这个分摊加回去，故同一 0.40 门槛下受击羊召回从 33/64 升到 56/64。完整均值/中位数/分位数见 [test_class_probabilities.csv](test_class_probabilities.csv)、[cal_class_probabilities.csv](cal_class_probabilities.csv)。

方案 3 没有新的类别头，仍使用同一个 5 类 softmax；方案 3 在活跃/获取帧上的类别概率另见 [scheme3_class_probabilities.csv](scheme3_class_probabilities.csv)。测试受击羊活跃帧的类别概率中位仍约为猪 .588、羊 .380（与方案 2 的 .588/.373 接近）；差异在于关联后选中的候选/保持状态，而不是另有一套类别概率头。

## 2. 校准集与测试集结果

“presence”= 最高分候选的中心落在目标掩膜 10×10 参考区域且分数≥门槛；“严格”= presence 且物种与真实相同。背景 FP 不要求定位。方案 3 的 active 是保持中的框定位命中目标，fresh 是当前帧有关联候选且定位命中；两者同时报告，避免把历史框当成当前检测。CAL->TEST 的参数选择只在 CAL 上发生。

### 2.1 固定门槛 0.40（受控评分对照）

测试集 9030/9031/9230/9231：

| 组 | n | 方案1 presence / 严格 | 方案2 presence / 严格 | 方案3 active / fresh |
|---|---:|---:|---:|---:|
| 牛 | 36 | 34 / 34 | 34 / 34 | 34 / 34 |
| 猪 | 36 | 35 / 35 | 35 / 35 | 35 / 35 |
| 正常羊 | 223 | 193 / 193 | 201 / 194 | 216 / 214 |
| **受击羊** | **64** | **33 / 13** | **56 / 20** | **64 / 62** |
| 近距（全部物种） | 94 | 87 / 87 | 87 / 87 | 87 / 87 |
| 远距 | 54 | 51 / 51 | 52 / 52 | 52 / 52 |
| 移动羊 | 147 | 124 / 124 | 131 / 124 | 146 / 144 |
| 普通背景（FP） | 160 | 6 | 11 | 11* |
| 困难背景（FP） | 352 | 3 | 12 | 12* |

`*` 方案 3 的背景列是**单帧获取**后的 FP；CAL 背景是独立 teleport 框，不是连续片段，所以这里没有把保持造成的延长计入。用 CAL 背景做“人为连续流”压力测试时，方案 3 在 empty 80 帧中 active 4 帧（fresh 2），在 hard 176 帧中 active 12 帧（fresh 4），相对方案 2 的 2/4 个新鲜 FP，保持会放大误报暴露，见 [background_stress.json](background_stress.json)。

正常猎物合计（牛+猪+正常羊，295 帧，固定 .40）：方案 1 262、方案 2 270、方案 3 active 285；受击羊 64 帧：33→56→64；近距 94 帧保持 87。普通/困难背景 FP 从 6/3 升到 11/12（方案 2、3 相同逐帧）。这是捕获目标存在性的收益和背景误报代价的并列结果。

### 2.2 按本轮 CAL 准则各自选门槛（方案 1=.32，方案 2=.40，方案 3 同前）

| 组 | 方案1 .32 presence / 严格 | 方案2 .40 presence / 严格 | 方案3 active / fresh |
|---|---:|---:|---:|
| 牛 | 35 / 35 | 34 / 34 | 34 / 34 |
| 猪 | 35 / 35 | 35 / 35 | 35 / 35 |
| 正常羊 | 209 / 206 | 201 / 194 | 216 / 214 |
| 受击羊 | 52 / 18 | 56 / 20 | 64 / 62 |
| 近距 | 92 / 92 | 87 / 87 | 87 / 87 |
| 普通背景 FP | 12 | 11 | 11* |
| 困难背景 FP | 16 | 12 | 12* |

完整逐组结果：[test_scheme_comparison_fixed040.csv](test_scheme_comparison_fixed040.csv)、[test_scheme_comparison_cal_selected.csv](test_scheme_comparison_cal_selected.csv)、[cal_scheme_comparison_fixed040.csv](cal_scheme_comparison_fixed040.csv)、[cal_scheme_comparison_cal_selected.csv](cal_scheme_comparison_cal_selected.csv)。

结果解释：

- **受击羊的漏检主要不是无框**，而是按 `obj×max(p)` 时物种概率分摊：测试受击羊最高候选的类别概率中位是猪 .618、羊 .350，三类之和约 .96。方案 2 在固定 .40 下把受击羊 presence 从 33/64 提到 56/64（+23 帧），正常羊 +8，牛/猪不变；代价是普通背景 FP 6→11、困难背景 3→12。
- 方案 3（CAL 选保留阈值 .25、保持 6 ticks）进一步把测试受击羊 presence 提到 64/64（fresh 62/64），正常羊 216/223；但这包含“已锁定目标用 .25 关联”的新增参数，且背景逐帧 FP 与方案 2 相同，尚未把保持对背景流的影响计进去。不能把全部提升归因于“关联/保持”，也不能忽略背景和狼的风险。
- 若按同一 U2 重新选门槛，方案 1 的 .32 会在测试上换回更多正常羊/近距召回（正常羊 209/223，近距 92/94），但受击羊仍低于方案 2（52 vs 56），同时空/困难背景 FP 增到 12/16。方案 2 不是对所有组都支配方案 1；它主要交换的是受击羊召回与背景 FP。
- **评分方式的结论**：把 `max(class)` 换成 `sum(prey class)` 确实能修复受击羊因类别不确定而造成的漏检；但它扩大了猎物候选的接受面，背景误报和下面课程中的狼误放行同时增加。单纯换分数形式不安全。

另：方案 1 的 .40 是原始冻结门槛；本轮按新效用重选时它本该是 .32。主表固定 .40 是为了隔离评分机制。若最终选择 .32，则方案 2 的受击/正常权衡需重新和 .32 的方案 1 比较，不能把 .40 方案 1 当作唯一对照。

## 3. 课程轨迹诊断（不是参数选择集）

课程回放仍使用 `course_hunt_04` 和 `course_hunt_05` 的原轨迹。第四轮出手标签沿用 [attempts.csv](../decision_review/attempts.csv)；第五轮 23 个出手标签是上一轮目视补充的 [round5_attempt_labels.json](round5_attempt_labels.json)。本轮只用这些标签做诊断。

### 3.1 67 个原出手帧

| 标签 | n | 方案1 presence | 方案2 presence | 方案3 active / fresh |
|---|---:|---:|---:|---:|
| 背景 + 不确定 | 14 | 0 | 2 | 6 / 5 |
| 狼 | 1 | 0 | 1 | 1 / 1 |
| 真实动物（牛/猪/羊） | 52 | 37 | 44 | 50 / 49 |
| 全部 | 67 | 37 | 47 | 57 / 55 |

拆分来自 [course_attempt_summary.csv](course_attempt_summary.csv)。方案 2 的 2 个背景阳性是 47 第 960、980 刻；方案 3 在原背景/不确定出手帧上 active 的有 47 的 912、928、960、980 和 401 的 628、868（fresh 除 401 868 外均为真）。**方案 2 把 83 第 504 刻的狼放行，方案 3 也在该帧获取/保持；这不符合“狼不是目标”的要求。**

完整逐帧见 [course_attempts_scoring.csv](course_attempts_scoring.csv)，每个出手前后 2 个决策见 [course_attempt_neighbors.csv](../yolo_01_review/course_attempt_neighbors.csv)；本目录的 [course_attempts_scoring.csv](course_attempts_scoring.csv) 可按 seed/truth 筛选。

### 3.2 83 狼（第五轮，460–616 共 40 个决策）

- 方案 1 ≥.40 猎物帧 7/40；方案 2 14/40；方案 3 active 21/40、fresh 13/40。
- 段内方案 2 最高候选的 5 类概率中位数：牛 .479、猪 .041、羊 .093、狼 .108、other .122；最高类 argmax 计数：牛 25、羊 8、猪 4、other 2、狼 1。网络仍主要用牛类解释狼。
- **504 刻**（原出手狼）：方案 1 最高猎物 `cow 0.365`，不达 0.40；方案 2 `cow 0.452`，达到 0.40；原始 5 类概率约为 `[cow .529, pig .028, sheep .097, wolf .161, other .185]`，猎物和 .654、非猎物和 .346。方案 3 在 504 active+fresh 并获取 cow。**换 prey-sum 分数后，原本被 0.40 拦住的狼出手会被放行。**
- **508/512/520 刻**：受击变红的狼在方案 2 下分数 .542/.476/.743；方案 3 通过保持/关联。508/512/520 的非猎物概率和 .093/.025/.052，冲突阈值 .50 不会拦住。
- 568 刻白狼方案 2 分数 .424（羊），588 刻背景/树干 .524，612 刻背景/树叶 .427。
- 非猎物冲突阈值 .50 对 504 无效，因为该帧 5 类 argmax 是 cow；若把阈值降到 0.346 以下，CAL 正常羊的最高非猎物概率已经达到 .344（99 分位 .333），会开始误伤 CAL 羊。**不存在一个既保住 CAL 羊又能稳健挡住 504 的简单阈值**；更要紧的是 508/520 的非猎物概率只有 .05–.09，需要真正的狼/非猎物训练数据或更可靠的分离机制，而不是继续调阈值。
- 证据：[wolf83_scoring.csv](wolf83_scoring.csv)、[course_diagnostics.json](course_diagnostics.json)。上一轮放大的图和 [zoom_05_83.png](../yolo_01_review/zoom_05_83.png) 仍可查看。

结论：方案 2/3 在本轮**解决受击羊漏检的同时，未满足不攻击狼的要求**；它甚至把方案 1 原本低于 0.40 的 504 刻狼帧纳入目标。若“不攻击狼”是硬约束，当前权重下不能直接采用方案 2 或方案 3。

### 3.3 607 黑羊（第五轮）

| tick | 方案1 | 方案2 | 方案3 |
|---:|---|---|---|
| 592 | sheep .435 | sheep .483 | active/fresh sheep .483 |
| 596 | sheep .441 | sheep .487 | active/fresh sheep .487 |
| 600 | cow .242 未过 | cow .512 过 | active/fresh cow .512 |
| 604 | sheep .245 未过 | sheep .414 过 | active/fresh sheep .414 |
| 608 | sheep .245 未过 | sheep .415 过 | active/fresh sheep .415 |
| 612 | cow .512 过 | cow .532 过 | active/fresh cow .532 |

方案 1 在 608 刻低于 .40，方案 2 因把牛/猪/羊概率相加把它抬到 .415 而放行；这解决了黑羊受击后“分数掉到门槛下”的问题。但 600–608 的非猎物概率和为 .377–.391（608 刻约 .389），低于冲突阈值 .50，方案 3 也不拦截；网络仍是把黑羊的物种概率拆到多个猎物类，而不是清楚识别。用方案 2/3 时，607 的出手时机会比原方案提前（596 已经过 .40）。分类概率中位（580–620 段）见 `course_diagnostics.json`：羊 .361、牛 .216、狼 .082、other .033、猪 .035，说明黑羊仍靠近牛/羊混合区。

### 3.4 11 成功追猪（第四轮 meat=365，第五轮 meat=973）

| 窗口 | 决策 | 方案1 presence | 方案2 presence | 方案3 active | 方案3 fresh | 方案 1 最长无框 | 方案 3 active 最长无框 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 04/11 132–364（入包前） | 59 | 42 | 49 | 53 | 46 | 4（开头 132–144） | 4（开头） |
| 05/11 748–972（最终成功） | 57 | 43 | 48 | 54 | 50 | 3（876–884） | 2（880–884） |
| 05/11 132–972（整轮上下文） | 211 | 161 | 179 | 200 | 177 | 8（448–476） | 5（580–596） |

- 两轮回放的 12 个出手帧（第四轮 196/212/352；第五轮 132/252/376/392/536/692/788/944/960），方案 2 和方案 3 都标为有猎物；方案 1 在第四轮 212/352、第五轮 536 会拦住。旧模型在第四轮 212/352、第五轮 536 也都出手了，因此新分数改变了这些原出手的触发。
- 方案 3 明显缩短了最终窗口的断档：active 最长 2 个决策，fresh 仍有 7 帧缺失、最长 3 个决策。所有 12 个原出手帧本身都通过方案 3。
- 这只是原轨迹诊断：它说明“若按这些参数/门槛、且这些帧上发生原动作，方案 3 不会在成功出手点挡住目标”，不能推出改策略后一定能拿到肉。旧模型 `seen` 在这些窗口也有漏帧（第四轮 4 帧、第五轮最终 3 帧），方案 3 active 的数值接近但不是逐帧相同。
- 证据：[seed11_continuity.json](seed11_continuity.json)、[course_frames_04_05.csv](../yolo_01_review/course_frames_04_05.csv)；逐帧方案输出在 [course_scoring_frames.csv](course_scoring_frames.csv)。

### 3.5 211 坡下猪

第五轮 211 的 10 个出手帧：

- 方案 1 presence 9/10（740 刻最高猪 .353 低于 .40）；
- 方案 2 presence 9/10（740 .37 仍未过；其余为猪）；方案 3 active 10/10、fresh 9/10。
- 方案 2 的最近 ≥.40 猎物框只有 5/10 盖住准星（按严格中心包含），目标框中心距离准星约 4–43 px，具体逐帧见 [pig211_attack_scoring.csv](pig211_attack_scoring.csv)。方案 3 的保持框在 7/10 个出手帧盖住准星，但它可能来自上一帧旧目标，不能当成“瞄准改善”的独立证据。
- 88 刻：方案 2 最近猪在左下 22.0 px，方案 3 活跃框距准星 3.6 px 但不是当帧 fresh；200 刻方案 2 最近框距准星 1.0 px（另一帧的 top/条件不同）。这进一步说明：旧控制器攻击时 YOLO 的分数/框中心并不总是与准星一致；“分数够了”不等于“瞄得准”。
- 离线回放没有实体距离/速度/遮挡真值，不能判定射程或命中率。上一报告“10 次出手仅 3 次红色变化”仍需受控实机测试分离射程、高低差、瞄准、命中和掉落；方案 2/3 的检测改进不等于解决 211 的瞄准问题。

### 3.6 47/401 背景（为什么背景风险不能只看测试集）

方案 2 在原出手帧上把 47 的 960/980 从低分抬过 0.40；方案 3 因保持/关联在 47 的 912、928、960、980 及 401 的 628、868 原出手帧处于 active。完整的每图统计：

| 轮/地图 | 决策 | 方案1 presence | 方案2 presence | 方案3 active | 方案3 fresh |
|---|---:|---:|---:|---:|---:|
| 04/47 | 300 | 44 | 62 | 120 | 80 |
| 04/401 | 300 | 24 | 48 | 78 | 52 |
| 05/47 | 300 | 72 | 80 | 124 | 75 |
| 05/401 | 300 | 24 | 38 | 81 | 55 |

401 的 868 刻尤其能说明机制：当前方案 2 的 top 类 argmax 是 wolf、分数 .21，方案 3 的冲突检查没有获取当前框，但保留的旧 cow 轨迹仍在 active 并以 .49 分继续，为背景误报。**非猎物冲突可以拒绝某些当前候选，却不能清掉旧轨迹；丢失保持会在背景上延长误报。**

在 401 的 868/884/900 原出手帧上方案 1/2/3 都没有当前猎物框通过；但 868 的方案 3 active 是旧轨迹，因此“原出手帧被拦截”与“背景没有假轨迹”不是一回事。

## 4. 受击羊为什么没学好：训练数据审计

审计对象是冻结 `yolo_01` 的训练配置和 FIT 原始数据，不重训。配置：`epochs=24, steps=80, batch=16, seed=237, parameters=237,748`；FIT 为 9010–9012 和 9210–9212；共 30,720 个训练样本。结果在 [training_audit.json](training_audit.json)、[fit_group_metrics.csv](fit_group_metrics.csv)、[fit_redphase_predictions.csv](fit_redphase_predictions.csv)。

### 4.1 采样比例

- 本地 FIT 的 96 帧 `red_phase` 羊全部是原始羊图像：`raw_counts['sheep/red_phase']=96`、`raw_counts['sheep']=453`。按 `SceneSampler` 公式，原始分支选中受击羊的概率为 2.12%。
- 精确计数与配置 `sprites` 一致：牛 164、猪 186、羊 628、狼 45、other 156；背景 1,207（含公开背景）。其中 96 个受击羊 sprites 占 628 个羊 sprites 的 15.3%。
- 合成/原始分支合计，约 **5.42% 的训练样本含至少一只受击羊**；期望约 0.0548 个受击羊对象/样本，即 30,720 个样本中约 **1,685 次受击羊对象曝光**；受击羊占所有羊对象曝光的 17.1%。因此不是“完全没采样到”。
- 真正有限的是多样性：96 帧来自 24 个 pose 序列（3 个 FIT seed ×8 个 pose，每个 4 帧）。CAL 是 8 个序列/32 帧，TEST 是 16 个序列/64 帧。

### 4.2 损失函数与增强

训练代码中（未改）：

- 每个物体只匹配到某一个尺度/一个 cell；`objectness` 正样本普通 BCE、负样本 focal 加权；类别使用该匹配 cell 的交叉熵；没有按受击/群体加权的损失，也没有跨帧一致性。受击羊在 loss 中与正常羊、牛、猪、狼同权。
- 类别交叉熵只在一个 label 上学习 `cow/pig/sheep/wolf/other`；推理方案 1 再取 `max`。即使对象性已学到，类别概率分到牛/猪/羊两侧也会把 `obj×max(p)` 压低；这正是方案 2 改变的机制。
- 增强是翻转、亮度/对比度、物体随机缩放/位置、对羊 sprite 的 32% “dark fleece” 变暗；**没有红色/受击色调增强，也没有把正常羊转成受击色**。受击色只来自这 96 个源帧。训练损失、采样和训练日志均未按受击组单独监控；checkpoint 选的是第 17 轮全局校准 utility，不是受击组指标。
- 模型只有约 23.8 万参数、24 轮；FIT 原始帧上正常羊严格也只有 319/357，说明整体也仍有欠拟合/漏帧，不是只有受击组的问题。

### 4.3 标签质量

- 96 帧 `red_phase` 的物种标签全部为 `sheep`。抽检拼接图 [fit_redphase_examples.png](fit_redphase_examples.png) 中掩膜落在受击变色的羊身上；未发现物种标签错配。
- 这些掩膜是采集脚本用前后差分加 `wool | red` 像素过滤得到的派生 mask（不是人工实例分割）；它可能只覆盖羊毛/红色像素而非整只羊，但包围框和类别是对的。检查时中位掩膜面积 178 px、10/90 分位约 90/300 px；可见标注偏紧，不建议把它当“精细实例分割”质量。
- 数据采集时移动序列只放一只羊；没有发现同一帧重复/跨类别标签冲突的证据。
- 结论：没有证据表明是“标签把受击羊标成猪”；更符合证据的是**类别颜色歧义 + 受击姿态/序列多样性有限 + 训练欠拟合/采样和损失没有专门处理这一子组**。要区分这些因素，需要允许重训后做受控消融（仅增加受击数据、改类别权重、加受击色增强、增加轮数/容量分开测试）；本轮禁止重训，无法给出唯一因果。

### 4.4 冻结模型在训练集上的拟合

为检查“是没看到还是没学会”，在 FIT 原始帧（不是增广后的合成批）上评估冻结模型，门槛 0.40：

| 组 | n | 方案1 presence / 严格 | 方案2 presence / 严格 |
|---|---:|---:|---:|
| cow | 54 | 52 / 52 | 54 / 54 |
| pig | 54 | 54 / 54 | 54 / 54 |
| 正常羊 | 357 | 319 / 319 | 327 / 323 |
| **受击羊** | **96** | **57 / 23** | **79 / 30** |

受击羊在训练集原始帧上也只有 23/96 严格判羊（方案 2 为 30/96），类别概率均值猪 .459、羊 .522，中位猪 .506、羊 .462；53/96 的 argmax 是猪。即使只看训练集，类别头也明显没有把红色受击羊稳定归为羊。

另外用 512 个**训练风格的单只受击羊合成样本**（训练背景、7–62px 随机尺寸、翻转、亮度/对比度、32% dark fleece）做近似检查：方案 1 presence 329、严格 78；方案 2 presence 397、严格 106；中位类别概率猪 .645、羊 .196。见 [fit_redphase_composite_probe.json](fit_redphase_composite_probe.json)。它不是独立验证，也不是完整的多物体训练批，但说明在合成分支的近似输入上，类别头仍强烈偏向猪，而对象性检测本身还能定位到部分目标。

## 5. 与上一轮“羊失败原因”的关系

- 上一轮的 `top_localized=False` 5 帧问题已更正（第 0 节）。它们全是低分失败中的子集；低分 61 帧仍是对的，但不能再说“定位错误为 0”。
- 方案 1 的主要失败仍是低分 61 + 错误物种但仍是猎物 20；方案 2 对受击羊的收益正是来自把多个猎物类概率相加（受击组测试 presence 33→56），不是新增了框或修改了 NMS 阈值。然而它把背景和狼的误报一起抬高。
- 若“牛/猪/羊内的类别波动”可以被接受，方案 2 的“类别错误但仍是猎物”那 20 帧本来就不是追击失败；真正的漏检是低分类的 61 帧，其中 5 帧还伴随定位错误。方案 2 的非猎物冲突不足以保证安全，尤其 83 的狼。

## 6. 限制

- 测试集、校准集没有狼/其他类别的独立标注；83 的狼诊断来自课程轨迹和目视/交接说明，不能当独立验证集。
- 非猎物冲突阈值、空间关联阈值并非全部由 CAL 确定；CAL 无多目标狼/其他动物序列，也无自然连续背景视频。方案 3 的背景 FP 在 CAL/TEST 只能按单帧统计；人为连续流和课程回放显示保持会放大误报。
- 方案 3 新增的较低关联阈值（.25）是 CAL 选出的参数；因此方案 3 与方案 2 的差异同时包含关联、保持、冲突和更低关联门槛，不是单独一种改动的效果。没有重训前，不能把这套机制当作最终控制器。
- “目标存在概率”是网络分数的描述性简称，不是经过校准的概率；阈值选择依赖我们定义的 U2，换 utility 结论会变（旧式三物种 presence utility 在固定 .40 时方案 1 高于方案 2）。
- FIT 的评估是训练集原始帧/训练风格合成近似，不是held-out；受试者相关帧不能当独立样本。
- 没有实际重训、DAPG、路线 3 训练链核验或游戏测试。鸡没有当前权重类别，不能评分。

## 7. 鸡与“不攻击狼”的下两步架构决策

按用户要求，狼不是目标，鸡应加入 YOLO；但不能同时“不重训”和“添加训练好的鸡类别”。**本轮做不到添加鸡，原因不是脚本问题，而是没有 chicken 输出头、没有 chicken 训练标签；直接扩类别会让原权重形状不匹配。** 当前实验因此只覆盖三类目标。下一步需要用户决定是否允许重训 `yolo_02`。

可选的下一步方向（尚未执行）：

1. **目标类**：建议 `cow, pig, sheep, chicken` 为猎物；狼和 other 保持非猎物/冲突类别（若希望简化，也可把狼并入 other，但这要作为单独架构决定，不能在本轮假装实现）。
2. **数据**：需要 128×128、带掩膜/框的鸡训练和独立验证数据，覆盖近距/远距、遮挡、受击颜色、不同亮度和白色鸡/棕色鸡；当前只有旧 64×64 pilot 鸡序列（2×120 帧，无掩膜），native_128 的 pilot_01 只有牛/猪/羊；`native_128/external_mobs/pairs.npz` 也只准备了牛/猪/羊。`prepare_mobs.py` 的公开数据 parquet 文件在本环境没有 pyarrow，扫描/准备鸡素材尚未做；下一环境需要处理。
3. **训练/评分**：新头加鸡（5→6 类会改变头输出通道）；目标存在分数是否采用 `obj × (Pcow+Ppig+Psheep+Pchicken)`，以及是否继续使用 max-class，应在允许重训后作为架构决策验证。鸡与受击羊/大目标/黑羊必须进入独立验证，不能只用旧测试或课程图调参。
4. **不攻击狼**：必须把狼/其他非猎物作为硬安全约束重新验证。当前方案 2/3 在没有新非猎物数据时不能保证；方案 3 的保持反而会延续背景假轨迹。若没有足够独立的狼/其他动物标定/验证，不应把方案 2/3 接入攻击闸门。

## 8. 文件与复现

新增目录：`experiments/hunt_20261214/native_128/yolo_01_scoring/`。上一版报告仅改了两处错误统计并加更正提示，权重、控制器、日志、第五轮代码没有修改。

主要输出：

- [score_metrics.json](score_metrics.json)：校准/测试全组指标、类别概率、参数选择。
- [test_scheme_comparison_fixed040.csv](test_scheme_comparison_fixed040.csv)、[test_scheme_comparison_cal_selected.csv](test_scheme_comparison_cal_selected.csv)
- [cal_sweep.csv](cal_sweep.csv)、[scheme_selection.json](scheme_selection.json)、[tracker_cal_grid.csv](tracker_cal_grid.csv)、[tracker_selection.json](tracker_selection.json)
- [localization_errors_5.csv](localization_errors_5.csv)、[localization_errors_5.png](localization_errors_5.png)、[localization_overlap_2x2.csv](localization_overlap_2x2.csv)
- [course_scoring_frames.csv](course_scoring_frames.csv)、[course_scoring_summary.csv](course_scoring_summary.csv)
- [course_attempts_scoring.csv](course_attempts_scoring.csv)、[course_attempt_summary.csv](course_attempt_summary.csv)
- [wolf83_scoring.csv](wolf83_scoring.csv)、[sheep607_scoring.csv](sheep607_scoring.csv)、[pig211_attack_scoring.csv](pig211_attack_scoring.csv)
- [seed11_continuity.json](seed11_continuity.json)、[course_diagnostics.json](course_diagnostics.json)
- [tracker_metrics.csv](tracker_metrics.csv)、[tracker_selection.json](tracker_selection.json)、[background_stress.json](background_stress.json)、[scheme3_class_probabilities.csv](scheme3_class_probabilities.csv)
- [training_audit.json](training_audit.json)、[fit_group_metrics.csv](fit_group_metrics.csv)、[fit_redphase_predictions.csv](fit_redphase_predictions.csv)、[fit_redphase_composite_probe.json](fit_redphase_composite_probe.json)
- [fit_redphase_examples.png](fit_redphase_examples.png)、[chicken_audit.json](chicken_audit.json)

脚本（都在本目录）：

- [common_scoring.py](common_scoring.py)、[score_eval.py](score_eval.py)、[tracker_eval.py](tracker_eval.py)、[course_scoring.py](course_scoring.py)、[course_analysis.py](course_analysis.py)、[summarize_schemes.py](summarize_schemes.py)、[scheme3_class_eval.py](scheme3_class_eval.py)
- [audit_training.py](audit_training.py)、[redphase_composite_probe.py](redphase_composite_probe.py)、[background_stress.py](background_stress.py)、[chicken_audit.py](chicken_audit.py)、[erratum_localization.py](erratum_localization.py)

复现顺序（WSL，先 `source /home/nxz/mc_hw/activate_mc.sh`）：

```bash
python experiments/hunt_20261214/native_128/yolo_01_scoring/score_eval.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/erratum_localization.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/tracker_eval.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/summarize_schemes.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/audit_training.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/course_scoring.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/course_analysis.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/background_stress.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/scheme3_class_eval.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/chicken_audit.py
python experiments/hunt_20261214/native_128/yolo_01_scoring/redphase_composite_probe.py
```

本轮停止在这里，等待下一步架构决策。
