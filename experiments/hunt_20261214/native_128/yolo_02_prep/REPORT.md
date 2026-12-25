# YOLO 02 六类数据准备报告（供 GPT 复核，2026-12-17）

> **状态（修复后，训练与 TEST 已完成）**：训练前数据修复已完成并通过零 box/mask 不一致校验；正式 A/B 训练已完成（单进程串行、从零，固定 40 epochs ×120 steps×batch 16），CAL-only 选择门槛和最佳轮次，TEST 已在冻结后完成最终验证。结果见 [TRAINING_REPORT.md](../yolo_02/TRAINING_REPORT.md)。**没有接入 DAPG，没有修改或覆盖 YOLO 01 权重，也没有使用课程地图。**  
> YOLO 01 仍为 `native_128/yolo_01/candidate.pt`，SHA-256 `bd82715c85540b1885f92c498280f22e005b38096b12ee390c9c0dc7d0537cb3`（本轮复核未变）。用户已允许为 YOLO 02 更改/新建权重并在其中加入鸡类别。
>
> **训练前修复摘要（详见 [DATA_FIX.md](DATA_FIX.md)）**：原 `9410–9415` 的静态 `object_box` 因采集脚本把 `np.where` 的 `(y,x)` 写反而有 1171/2381 个框错误（482 个 IoU<0.5、125 个框内无 mask 像素）；原始文件保留，修复版 [local_yolo02_fixed/](local_yolo02_fixed/) 从每个 `object_mask` 重新生成 `[xmin,ymin,xmax+1,ymax+1]`，全部存储框与掩膜不一致数为 0。**没有统一交换坐标**；moving 组原本正确的框也重新从掩膜生成。公共 `public6_fixed` 中 rabbit 44 个剔除、mooshroom 13 个改归 cow；本地 rabbit 12 帧剔除、moving 序列内完全重复帧 374 帧按序列降重但保留 moving 组。正式训练使用 [fixed_data_manifest.json](fixed_data_manifest.json)、[split_manifest_fixed.json](split_manifest_fixed.json)。  
> **受击计数更正**：每个 split 的 hit 序列合计 204 帧（`hit` 180 + `black_sheep_hit` 24）中，**狼 36 帧单列**；受击猎物为 **168 帧**（cow/pig/sheep/chicken 144 + 黑羊 24），不是此前的 204。命中五类 `hit` 的 180 帧 = 受击猎物 144 + 狼 36。

## 1. 结论摘要

1. **六类数据已经准备**：`cow, pig, sheep, chicken, wolf, other`。公开 Minecraft Mobs 本地两分片已实际扫描并提取六类；只用了已有的 `train-00000-of-00035.parquet`、`train-00010-of-00035.parquet`，**未重复下载**。
2. 修复后公开数据为 3341 个合格实例、1014 张背景（原始 3385 个；rabbit 44 个剔除、mooshroom 13 个从 other 改归 cow）：chicken 103、wolf 40、other 2747、cow 127、pig 141、sheep 183。公开数据按 **scene** 分成 train 场景 0–6、cal 场景 8、test 场景 7/9；**没有场景跨集合**。
3. 本地原有 128×128 数据只有 cow/pig/sheep/empty 和困难背景标签；原有 chicken 只有 64×64 无掩膜 pilot，狼只有公开数据。为补六类与条件缺口，新增了 **6 张非课程动物地图（9410–9415）**和 **5 张非课程连续困难背景地图（9420–9424）**。新数据按地图整体分到 train/cal/test，不跨集合。
4. **补采覆盖**：正常/近/远、近距、受击、黑羊、群体狼、鸡、其他动物、连续困难背景；另有额外的 AI-on live 序列（组名 `moving`，但多数实际静止，不能当作可靠运动集，详见 5.4）。本地 MineRL 服务是 Minecraft **1.11.2**，goat/fox/camel/parrot 等 1.21.11 生物无法在本地补采，改由公开数据覆盖。
5. **修复后分割总量**（对象标注 / 背景图）：train 3509 / 1839，cal 1075 / 821，test 1313 / 922。对象类分布和 map/source 归属见第 4 节。没有发现跨 train/cal/test 的重复图像或同一序列跨集合。
6. **标签检查**：公开掩膜来自游戏标注；本地掩膜全部来自前后帧差分（未用检测器）；受击序列全部检测到红色偏移；group wolf 每帧对象数与该组目标狼数一致；连续背景帧全不重复；无跨集重复。**细节和限制见第 5 节。**
7. **A/B 训练方案**见第 6 节：A = 现有网络 + 六类监督；B = 同数据同预算 + 独立猎物/非猎物二分类辅助头。主要建议是 **从零训练的 A/B 主对照**，因为 YOLO 01 已见过全部公开场景，热启动会使公开场景 7/8/9 失去独立性。A 六类头约 237,854 参数，B 增加一个猎物 logit/尺度后约 237,960 参数。
8. **控制器方案**另见 [CONTROLLER_DESIGN.md](CONTROLLER_DESIGN.md)：方案 3 类关联/保持只用于接近和追踪；攻击只接受当前帧真实检测、准星覆盖、近距确认、非猎物排除。丢失目标允许短暂保持，禁止仅凭历史框挥击。

## 2. 本地数据盘点和公开分片核查

### 2.1 本地已有资源

- `native_128/9010–9031.npz`：原有受控 cow/pig/sheep/empty，含 9010–9012 的训练图、9020 校准、9030/9031 测试；全部有掩膜，128×128。
- `native_128/edges_01/9210–9231.npz`：原有 6 张困难背景图（drop/level/flower/birch/stone/hill），独立 teleport 采样，无动物。
- 原有 YOLO 01 训练用：9010–9012 + 9210–9212；原有 CAL：9020/9220；TEST：9030/9031/9230/9231。YOLO 02 主划分采用原训练图，CAL/TEST 原图保留为 `legacy` 对照，不用于 YOLO 02 选参。
- 原有公开数据：`external_mobs/pairs.npz`（cow/pig/sheep）和 `yolo_01/nonprey.npz`（wolf/other）。**YOLO 02 不直接复用这两份旧 public 文件**，因为旧提取没有保留 scene 级分组，且 YOLO 01 已用它们训练；复用会破坏新的公开场景留出。新 `public6` 从原始 parquet 重新提取。
- 旧 64×64 chicken pilot 只有 `pilot_02/Chicken`、`pilot_03/Chicken` 的 frames，无掩膜、无 YOLO 框/类别；`flock` 是旧 64×64 moving sheep，有掩膜但分辨率和类别都不符合本次 128×128 六类训练。未使用。
- `field_01/02/03` 是 unlabeled 128×128 自然地图（仅 frames/ticks），未用作训练、校准或测试；`course_hunt_01–05` 和 EVAL_SEEDS 11/23/47/83/149/211/307/401/503/607 只保留为后续诊断。
- 旧 YOLO 01 本地数据没有 chicken、wolf 或 `other` 的带掩膜 128×128 训练标签；狼素材只有公开 1.21.11 提取。这是本轮补采的原因。

### 2.2 两个本地公开 Minecraft Mobs 分片

使用 Windows `D:\Dofbot_2026_conda\python.exe`（pyarrow 23.0.1）直接读取本地 parquet，没有联网下载：

- `native_128/external_mobs/train-00000-of-00035.parquet`
- `native_128/external_mobs/train-00010-of-00035.parquet`

两文件合计 1920 行；公开来源 revision `be74c8480a9c67adcedf44facd58d556e34c08d3`，CC BY-NC 4.0；SHA-256 记在 [public6/manifest.json](public6/manifest.json)。两个分片合并后覆盖 10 个场景（0–9）。公开原始 `split` 列全为 train，因此本节自行建立 scene 级留出。

公开提取结果（合格条件：overworld、非 aerial/underwater、area≥180、非 crowd/dark/invisible、truncated≤0.45、visibility≥0.35；裁成最大边 96 像素并保留掩膜）：

| YOLO 类别 | 训练 scenes 0–6 | 校准 scene 8 | 测试 scenes 7/9 | 合计 |
|---|---:|---:|---:|---:|
| cow | 92 | 15 | 20 | 127 |
| pig | 97 | 13 | 31 | 141 |
| sheep | 124 | 18 | 41 | 183 |
| chicken | 74 | 14 | 15 | 103 |
| wolf | 24 | 5 | 11 | 40 |
| other | 1899 | 301 | 547 | 2747 |
| 合计 | 2310 | 366 | 665 | 3341 |

- 修复后公开类别：mooshroom 13 个并入 cow（train 6、cal 2、test 5）；rabbit 44 个全部剔除（train 29、cal 1、test 14），不作为 other/负样本。原始 [public6/](public6/) 保留；训练使用 [public6_fixed/](public6_fixed/)。
- 背景图仍为 1014 张：train 711、cal 101、test 202。全部按所属 scene 分组；背景图哈希无重复。
- `other` 定义为：**除 cow/pig/sheep/chicken/wolf、rabbit 和 player 之外的所有类别**。修复后共 72 个源类别；`mooshroom` 已单列归 cattle，`rabbit` 已排除。本地 `other` 中的 rabbit 也一并排除。`player` 的 45 个实例仍被显式排除。每个 sprite 保留 `source_category`。
- 公开掩膜由游戏生成（不是人工），2D mask 面积范围 141–8465、中位 1124；96×96 黑边 sprite 与 `bbox` 对应。抽检图见 [preview_masks.png](public6/preview_masks.png)。
- `prepare_public6.py` 逐对象记录 `image_id/obj_id/scene/spot_id/split/source_category`，并断言 `(image_id,obj_id)` 唯一；没有公开场景跨集合，也没有重复图像哈希。原始 1.21.11 数据与本地 1.11.2 服务存在版本域差，见第 7 节。
- 未再下载 35 个分片中的其他文件；修复后已有两分片提供 594 个非 other 的公开实例（cow/pig/sheep/chicken/wolf），再加本地新图足以做本轮训练补充，避免了重复下载。若要继续扩充公开域，需要在下载后**重新按 scene 检查并划分**，不能把同一 scene 同时放进训练和验证。

## 3. 新增非课程补采（Minecraft 1.11.2）

### 3.1 地图与划分

六张动物地图、五张连续困难背景地图，均为新 seed，未与课程 EVAL_SEEDS 或已有 YOLO 01/field map 重叠：

| 集合 | 动物地图 | 连续困难背景地图 |
|---|---|---|
| train | 9410, 9411 | 9420 |
| cal | 9412, 9413 | 9421, 9422 |
| test | 9414, 9415 | 9423, 9424 |
| legacy 对照（不用） | — | — |

新地图均为 `arena(seed, resolution=128, custom_blocks=terrain/layout)` 的受控平地/边缘场景，关闭 MobSpawning、randomTickSpeed；无课程地图、无地图测试轨迹、无 DAPG。每轮按 AGENTS.md 检查 C 盘空间（采集时均 ≥9.4 GiB 可用）且一次只运行一个 Minecraft 进程；结束后无 Java/Xvfb 进程。C 盘当前约 10.7 GiB 可用。

### 3.2 每张动物地图的内容

每张动物地图共 103 个静态/受击/群体序列 + 12 个额外 AI-on live 序列（`moving`，见 4.4）：

- 五类 `cow/pig/sheep/chicken/wolf`：各 8 个 normal near/far、4 个 close、3 个 hit 序列；hit 每个序列记录 tick 0、1、3、6、9、12。
- 黑羊：4 个正常、2 个受击（`Color:15b`），记录在 `black_sheep` / `black_sheep_hit`。
- 群体狼：每图 6 个组，组内 2–4 只狼（`group_wolf`），使用多对象关系式标注。
- 其他动物：本地 1.11.2 支持 horse、donkey、llama、creeper、spider、enderman、slime 各 2 个静态序列（`other`）；rabbit 2 个序列已剔除，不作为负样本。修复版文件在 [local_yolo02_fixed/](local_yolo02_fixed/)；原始采集在 [local_yolo02/](local_yolo02/)。
- AI-on live：`cow/pig/sheep/chicken/wolf` 各 2 个、黑羊 2 个（`moving`）。这些序列的 AI 未关闭，但实际运动很弱，见限制；修复版按序列移除完全重复帧（保留 moving 组）。
- 原始采集 6 张动物图、2327 帧、2381 个对象；修复并剔除 rabbit/按序列降重后为 **1941 帧、1995 个对象**。所有 box 都从 `object_mask` 重新生成，且全部存储框/掩膜不一致为 0。每图 schedule、失败计数在原始 `local_yolo02/{seed}.json`；修复信息在 `local_yolo02_fixed/{seed}.json`。

采集标签完全来自 `before`/空场景/`after` 的 RGB 前后差分：
- 单目标使用原有 `difference` 中心主连通域；
- 群体狼用连通域，按期望狼数选取分离的目标框/掩膜（未用检测器）；
- 受击组包含所有目标类（含 chicken、wolf、黑羊）；攻击发生在 tick 1，红色偏移在 tick 3 出现。
- 初次试采曾尝试 goat/fox/camel/parrot，本地 1.11.2 报 `Skipping Entity`，未写入最终数据；最终 `other` 使用上述 8 个 1.11.2 支持物种。日志：[yolo02_collect_9410.log](../../../../logs/yolo02_collect_9410.log)、[yolo02_collect_9410_v2.log](../../../../logs/yolo02_collect_9410_v2.log)、[yolo02_collect_animals_rest.log](../../../../logs/yolo02_collect_animals_rest.log)。

### 3.3 连续困难背景

5 张背景图均使用 `collect_edges.layout` 的 drop/level/flower/birch/stone/hill 受控地形，但不采用原来独立 teleport 的 176 帧/图；每图生成 12 段连续相机扫描（每种地貌 2 段、每段 30 帧、每 4 tick 一帧），共 360 帧/图、1800 帧、无对象标签。与旧 `edges_01` 不同，这些是连续序列。示例见 [9423_qa.png](local_yolo02_bg/9423_qa.png)。

## 4. 划分、计数和序列隔离

### 4.1 主划分

| 集合 | 公开 Minecraft Mobs（scene 级） | 本地旧 YOLO 01 受控图（map 级） | 新增本地动物图（map 级） | 新增连续背景图（map 级） |
|---|---|---|---|---|
| train | scenes 0–6 | 9010–9012（动物/empty）、9210–9212（困难背景） | 9410, 9411 | 9420 |
| cal | scene 8 | — | 9412, 9413 | 9421, 9422 |
| test | scenes 7, 9 | — | 9414, 9415 | 9423, 9424 |
| legacy 对照 | — | 9020/9030/9031（动物）、9220/9230/9231（背景） | — | — |
| 排除/诊断 | — | 课程地图 EVAL_SEEDS、field_01/02/03 | — | — |

- 旧 YOLO 01 的 CAL/TEST 只保留为 legacy 对照（不参与 YOLO 02 训练、选参或主验证）。
- 公开 7/1/2（7 train 场景、1 cal、2 test）是本次选择；公开 7/9 为 test、8 为 cal。公开 7/9 只有 15 个 chicken sprite、11 个 wolf sprite，所以公开 test 只作为**源域外部检查**，本地 9414/9415 是主验证。
- 所有新地图的整张地图都在同一集合；同一连续序列不可能跨集合。任何新地图的失败/重采都只能独占该地图。

### 4.2 数量（对象标注 / 背景图）

对象数按 YOLO 6 类统计，背景数按图像；公开部分为 sprite/background，且公开 train 为 scenes 0–6：

| 类别或资源 | train | cal | test |
|---|---:|---:|---:|
| cow | 274 | 141 | 144 |
| pig | 241 | 118 | 147 |
| sheep | 762 | 220 | 240 |
| chicken | 149 | 115 | 93 |
| wolf | 156 | 152 | 114 |
| other | 1927 | 329 | 575 |
| **对象合计** | **3509** | **1075** | **1313** |
| **背景图** | **1839** | **821** | **922** |

对象合计包含：公开 scenes 0–6/8/7,9 的修复版、旧 YOLO 01 训练图、新 9410/9411/9412/9413/9414/9415 的修复版。背景合计包含公开背景、旧 YOLO 01 的 wall/open 与困难背景（仅 train）、以及新背景 9420/9421/9422/9423/9424。详细逐组计数见修复后的 [split_manifest_fixed.csv](split_manifest_fixed.csv) 和 [split_manifest_fixed.json](split_manifest_fixed.json)。

#### 新本地动物图的类别

| 类别 | train | cal | test |
|---|---:|---:|---:|
| cow | 128 | 126 | 124 |
| pig | 90 | 105 | 116 |
| sheep | 185 | 202 | 199 |
| chicken | 75 | 101 | 78 |
| wolf | 132 | 147 | 103 |
| other | 28 | 28 | 28 |
| 合计对象 | 638 | 709 | 648 |
| 帧数 | 618 | 689 | 634 |

#### 新本地动物图的条件/组帧数（非对象数）

| 条件 | train | cal | test | 说明 |
|---|---:|---:|---:|---|
| normal_near | 40 | 40 | 40 | 五类目标各 4 个/图 |
| normal_far | 40 | 38 | 40 | 9412 两个 far 序列无掩膜失败 |
| close | 40 | 40 | 40 | 五类目标各 4 个/图 |
| hit（全部五类，含狼） | 180 | 180 | 180 | 其中 prey 144、wolf 36 |
| black_sheep | 8 | 8 | 8 | 每图 4 帧 |
| black_sheep_hit | 24 | 24 | 24 | 每图 2 个序列 ×6 帧 |
| group_wolf | 12 | 12 | 10 | 测试两图各 1 个 4 狼组件失败；其余组对象数为 2–4 |
| other | 28 | 28 | 28 | 7 个保留的本地其他物种 ×2 帧 ×2 图；rabbit 已剔除 |
| moving（AI-on live，保留并按序列降重） | 246 | 319 | 264 | 原始 397/398/408；每序列内完全重复帧删除 |

要点：每集合都有 chicken、正常/近距/群体/受击 wolf、黑羊（含受击）、受击 prey、近距大目标，以及单独 360/720/720 帧的连续困难背景。group wolf 的**对象数**为 train 32、cal 32、test 24（因为每帧 2–4 个对象）。

**用户点名的条件在新增本地地图中的覆盖（帧数；group 另列对象数）**

| 条件 | train | cal | test | 说明 |
|---|---:|---:|---:|---|
| 正常 wolf near/far | 16 | 15 | 16 | 9412 一个 far 序列失败 |
| 近距 wolf | 8 | 8 | 8 | 每图 4 个 close |
| 群体 wolf | 12 帧 / 32 对象 | 12 帧 / 32 对象 | 10 帧 / 24 对象 | 2–4 只/帧；测试各 1 个 4 狼组失败 |
| 受击 wolf | 36 | 36 | 36 | 3 序列 ×6 帧/图 |
| chicken（修复版全部） | 75 | 101 | 78 | 含 normal/close/hit/moving；moving 已按序列降重；9412 缺 1 帧 |
| 黑羊（正常+受击） | 32 | 32 | 32 | 8 正常 +24 受击 |
| 受击 prey（cow/pig/sheep/chicken + 黑羊受击） | 168 | 168 | 168 | 五类 hit 中猎物 144 帧 + 黑羊受击 24 帧；**不含 wolf** |
| 受击 wolf（单列，永不作为可攻击目标） | 36 | 36 | 36 | 五类 hit 中的 wolf 3 序列 ×6 帧/图 ×2 图 |
| 近距大目标（牛/猪/羊） | 24 | 24 | 24 | 每图 3 类 ×4 序列 |
| 连续困难背景 | 360 | 720 | 720 | 新 9420/9421–9422/9423–9424，无对象 |

### 4.3 完整公开来源

- 旧 YOLO 01 train：9010/9011/9012 的 cow 54、pig 54、sheep 453（含 96 帧 red_phase）及 240 帧 wall/open 背景；9210/9211/9212 的 528 帧困难背景。
- 这些旧图只作 YOLO 02 **train**，其中羊/牛/猪的 moving、红相、前景背景等可作为额外的训练样本；没有 chicken/wolf/other。
- 旧公开 pairs/nonprey 没有带入：原因是没有 scene 级元数据且 YOLO 01 已见所有公开场景。新 `public6` 的训练 scenes 0–6、cal 8、test 7/9 是唯一公开来源。

### 4.4 AI-on live 的注意点

`moving` 组是为了探查新类别运动而额外采集的；实际 72 个序列的质心跨度中位仅 0.29 px，只有 8.3% 序列跨度 >2 px，最大 54 px。这是**有限的 AI-on live 数据，不足以作为可靠运动鲁棒性证据**。主验证报告应把 `moving` 单独列出，不得把它与 83/607 等课程运动结论混同；若 GPT 要求，可后续用受控位移/真实移动目标补采。它没有跨集合，也不改变 map split。

### 4.5 数据格式

- 新本地动物地图：`local_yolo02/{seed}.npz` 为关系式存储：
  - `pov`、`frame_sequence`、`frame_group`、`frame_tick`、`frame_map`、`frame_split`；
  - `object_frame`（指向帧）、`object_species`、`object_group`、`object_mask`、`object_box`。
  因而一帧可以有多只狼（group wolf）；没有目标的背景帧在背景图中单独保存。
- 新连续背景：`local_yolo02_bg/{seed}.npz` 有 `pov` 和同样的 `frame_sequence/group/tick/map/split`，没有对象数组；group 为 drop/level/flower/birch/stone/hill。
- 公开六类：`public6/sprites.npz` 有 `pov`（96×96）、`mask`、`species`、`source_category`、`image_id`、`obj_id`、`spot_id`、`scene`、`split`、`time`；`backgrounds.npz` 有 128×128 背景及 `image_id/spot_id/scene/split/time`。`time` 只保留非 night 行。
- 旧 YOLO 01 的 `*.npz`/`pairs.npz`/`nonprey.npz` 格式未改；训练 sampler 若要合并旧格式，需要适配器把单掩膜帧和新关系式帧统一为 `(image, [(class,x1,y1,x2,y2,mask)])`。

## 5. 标签质量检查

结果汇总在 [qa_summary.json](qa_summary.json)，每图可复查 `local_yolo02/{seed}_qa.png`、`local_yolo02_bg/{seed}_qa.png`。

### 5.1 公开数据

- 修复后 3341 个 sprite 均为 96×96、掩膜面积 141–8465（中位 1124）；背景 1014 张，全部 0–9 场景均有。`player`、`rabbit` 被排除；`mooshroom` 归入 cow。原始 3385 个提取见 [public6/](public6/)，修复版见 [public6_fixed/](public6_fixed/)。
- sprite 图像哈希无重复；背景图像哈希无重复；`scene→split` 在所有 sprite 和 background 上一致。各 scene 的类别分布见 `qa_summary.json`。
- 视觉抽检 [preview_masks.png](public6/preview_masks.png)：掩膜落在目标本体，类别与源类别一致；未发现明显错标。公开掩膜来自游戏自身，可信度高于本地差分掩膜，但这里仍是公开游戏版本 1.21.11 的渲染。

### 5.2 本地差分掩膜与受击证据

- 本地新图原始 2327 帧、2381 个对象；修复版 1941 帧、1995 个对象（rabbit 12 帧剔除、moving 内重复帧 374 帧按序列降重），全部帧有至少一个对象；每张图各对象掩膜面积中位数约 139–171 px，范围最小 11、最大 2551。没有空掩膜。
- **受击颜色**：tick 3 相对 tick 0 的掩膜内 `R − mean(G,B)` 偏移，按物种：cow 18/18 正、pig 18/18、sheep 30/30（含黑羊受击）、chicken 18/18、wolf 18/18；总 102/102 序列均正。tick 1 与 tick 0 常相同，实际红闪在 tick 3 出现（因此保存帧为 0/1/3/6/9/12）。
- **黑羊**：`Color:15b` 标签写入，目视掩膜落在深色羊上；黑羊正常与受击都记录。
- **群体狼**：所有保留的 group_wolf 帧，对象数量 = sequence id 中的期望狼数（2–4）；9414/9415 的 4 狼序列各 1 个因连通域分裂/合并失败，已跳过，故 test 只 5 个 group 序列；这是失败记录而非错误标签。
- **连续困难背景**：1800 帧全部哈希不同；test 图 9423 的连续帧 MAE 中位 11.0（4 tick 间隔），行为连续相机扫描。
- **跨集合检查**：本地上千帧中，**跨 split 的完全相同图像哈希为 0**；`frame_split` 在整个 map 一致。序列深度在单地图内，未发现跨集重复。
- **重复帧来源**：修复版同一序列内仍有 38 个重复哈希组（39 帧）：hit 35 帧、black_sheep_hit 4 帧；hit 是 tick 0/1 尚未红闪的相同画面。**moving 组已按序列删除全部完全重复帧**（原 101 个 moving 重复组，共删除 374 帧），当前 moving 重复帧为 0；moving 保留但按序列/条件采样。剩余 hit 重复不是跨集泄漏。

### 5.3 标签质量限制

- 本地标签是 RGB 差分连通域，不是游戏内部实例分割；可能包含阴影/缺失部分，羊/黑羊的深色毛发和遮挡处更明显。当前 QA 只做程序化面积/对象数检查加抽检图，不是逐像素人工复核全部保留的 1995 个对象（原始 2381 个）。
- 公开 sprite 只保留对象本身，周边可能被裁掉的邻居不在标签内；训练 sampler 只把已掩膜对象贴到背景上，不把未标注邻居当负样本。公开 heldout 评估也只能用其 sprite/背景的合成图，不能当作完整自然帧检测。
- 受击组的黄色/红色闪光是渲染效果，和黑羊的深色外观属于域差；不能用“红相是否检测到”代替真实命中/掉落。
- local `other` 只有 8 种 1.11.2 物种；公开 `other` 有 74 种且来自 1.21.11；local 验证对公开 `other` 的覆盖有限。

## 6. YOLO 02 A/B 正式训练（已完成）

训练和 TEST 结果见 [TRAINING_REPORT.md](../yolo_02/TRAINING_REPORT.md)。本节保留训练前设计和选择规则；最终阈值/epoch 见 [FROZEN_SELECTION.json](../yolo_02/FROZEN_SELECTION.json)。

### 6.1 分类学与权重

- 新 class 顺序：`cow, pig, sheep, chicken, wolf, other`；猎物 = 前四类，非猎物 = wolf/other。
- A：现有 TinyYolo 架构，head 每个尺度输出 `1(objectness)+4(box)+6(class)=11` 通道。参数约 237,854。
- B：同特征提取器，每个尺度增加 1 个独立 `prey` logit（实现为与六类 head 并列的独立 1×1 分支，因此共享层参数形状与 A 完全一致，可直接复制 A 的初始共享权重）。参数 237,960；A 为 237,854。B 的六类头保持不变，这样物种分类和猎物判断可分别统计。
- 用户已允许更改/新建权重。**主对照从零开始**：YOLO 01 训练曾使用两份公开 shard 的全部 10 个 scene（旧 prepare_mobs/prepare_yolo 都没有 scene 留出），如果以 YOLO 01 权重热启动，公开场景 7/8/9 将受到预训练污染，不能宣称独立。YOLO 01 权重文件保持未动；迁移方案未执行。
- 无课程地图进入任何训练或选参。

### 6.2 数据来源和排除

- A/B 使用**完全相同**的修复后训练数据：公开 scenes 0–6 的 sprite/背景 + YOLO 01 本地训练图 + 新 9410/9411 + 9420；输入为“本地原始 128 帧 + 公开 sprite 合成”混合。旧公开 pairs/nonprey 不直接复用。训练 sampler 只实例化 train split。
- 公开场景 8 只进入 CAL；7/9 只进入 TEST；主 CAL/TEST 是新 9412/9413/9414/9415 加连续背景 9421–9424。CAL 门槛/最佳 epoch 选择同时使用本地 CAL 和公开 scene 8 held-out 评估（后者是固定 seed 的 sprite-on-background 合成 + 背景-only 帧）；TEST 仅在最终冻结后运行。旧 YOLO 01 CAL/TEST 仅 legacy 对照。
- 公开 heldout 的验证不能把 7/8/9 的 sprite 与训练背景混用；任何 public 评估合成都限制在同一 split 的 sprite/背景内。
- 无效/未使用：course 图、field 未标注帧、旧 64×64 pilot/flock、YOLO 01 public 旧文件、YOLO 01 CAL/TEST 旧图用于主选参。

### 6.3 采样器（A/B 相同）

本轮实际 sampler（A/B 相同，逐 step 锁定相同 batch）以 YOLO 01 的采样逻辑为骨架，但用**条件/类别平衡**替代简单均匀：

- 30% 修复后的本地原始帧（旧 YOLO 01 训练图 + 9410/9411 + 本地背景）；按 8 个条件等概率分层：normal、close、hit、black、group、other、moving、background。新地图 group 帧保留所有对象；moving 已按序列降重；背景仅来自训练本地背景。
- 70% 合成图：
  - 55% 一般合成：训练背景 + 0–3 个训练内公开 sprite；类别概率 `cow .16, pig .16, sheep .18, chicken .18, wolf .16, other .16`；`other` 先按源类别均衡再取 sprite。
  - 15% 强制群体狼合成：训练背景 + 2–4 只训练内公开 wolf sprite，保证 multi-wolf 训练样本；9410/9411 的真实 group 帧也在 raw 分支保留。
- 所有对象来自训练 split；不采样 CAL/TEST/legacy 的 sprite 或背景。组 wolf 真实多对象帧和合成多狼均生成逐个对象标签。背景零对象合成提供硬负样本；新 9420 连续背景提供时间相关负样本。
- 公开 heldout 评估使用固定 seed 的独立合成评估器，只抽对应 split 的 sprite/背景和类别，不参与训练；CAL 包含公开 scene 8，TEST 仅在冻结后运行。
- 固定 data seed=20261217；每个 batch 的 RNG 由 `(seed, epoch, step)` 唯一确定。A/B 使用同一 sampler 和同一组 seeds，逐 step 图像、标签和增强一致。

### 6.4 预算与优化

- 实际预算：**40 epochs × 120 steps × batch 16 = 76,800 图像/臂**。A/B 完全相同；不改采样数。CPU 2 threads、单进程串行（先 A 后 B），沿用 YOLO 01 的 AdamW lr 2e-3、weight decay 0.0005、OneCycle（pct_start 0.08）、梯度裁剪 10。
- A 的 loss：objectness + box regression + 六类 CE；B 在此基础上对匹配到的每个对象加 `λ × BCE(prey_logit, prey_label)`，λ=0.5；不把背景格作为二元猎物负样本。B 的 aux 是独立 1×1 分支，共享层初始权重由 A 的同一初始 state 复制。
- 主对照使用**固定最终 epoch 40**；同时保存 CAL 最佳权重。CAL-only 预注册选择规则：在 CAL（本地 9412/9413 + 公开 scene 8 固定评估集）上，每轮扫 target-score 阈值，要求 **wolf 误放行 0、背景帧误报率 ≤1%**，再最大化 prey recall；同 recall 下较低阈值优先。CAL 最佳 epoch 在所有可行轮次中取 prey recall 最高者，平局按较低背景误报、较低 wolf 误报、较晚 epoch 选择；若没有可行阈值，则回退为最小 wolf、最小背景、最大 prey。任一 TEST 结果都不参与该选择。
- 训练输出目录：`native_128/yolo_02/`；A/B 每轮 checkpoint、`A/B_final.pt`（epoch40）和 `A/B_cal_best.pt` 将分别保存。训练脚本不加载/不评估 TEST。

### 6.5 独立统计（不是只看一个总分）

在 CAL 选择运行阈值（只用 CAL；TEST/课程不用），报告下列**分开**的表：

1. **定位**（不看类别）：按 objectness/类无关 NMS 对每个 GT 对象计算 center-hit、IoU≥0.5、box 中心误差；对 normal/close/hit/group 多对象分别报告。
2. **物种分类**：在定位成功的对象上，六类 top-1、每类召回/精度、6×6 混淆、macro-F1；chicken/wolf/other 单列；组 wolf 按对象计。
3. **猎物/非猎物**：A 用四目标类概率和，B 用独立 aux 头（同时报告六类和作对照）；报告 AUROC、AP、在 CAL 选定阈值下的 target recall、wolf/other/background 假猎物率。公开版本指标只做外部检查。
4. **目标/场景切片**：normal near/far、close（含近距离大目标）、hit、black_sheep、hit prey、group_wolf、chicken、other、连续 hard background；背景按帧和按序列报告。
5. **安全相关**：当前帧 wolf 被许可为猎物、背景假目标、多狼组、丢失历史假目标（控制器阶段另审）；不得只用平均 utility 掩盖 wolf/背景风险。
6. **辅助监督效果**：报告 B 的 aux 头是否单独优于 A 的 class-sum，以及 six-class 分类/定位是否退化。CAL 门槛/epoch 规则已在 6.4 预注册；任何 TEST 结果只用于最终冻结报告。

### 6.6 拟合、对照和后续

- 这些新地图是受控合成域，不是自然出生地图；课程地图只做后续诊断，不作为训练/选参集。
- 模型选择/阈值仅在 CAL；课程 83/607/11/211 等只在选定后回放诊断，不反过来调参。
- 评测保留 YOLO 01 作为旧类（cow/pig/sheep/background）的 legacy baseline，可在新本地 test 地图上比较；公开场景 7/9 不用于 YOLO 01 公平比较，因为旧模型训练时见过全部公开场景。

## 7. 限制与需要 GPT 决策的点

**重要限制**

1. 本地 Minecraft 为 1.11.2，公开 Mobs 数据是 1.21.11；本地无法采集 goat/fox/camel/parrot 等新物种；`other` 两侧域差明显。公开 heldout 相关指标只能作外部检查，不能代替本地 9412–9415 的受控验证。
2. 仅有 2/35 个公开分片；未下载其他分片。若扩大公开训练/验证，需下载后重新按 scene 划分，避免与旧两分片或 YOLO 01 的旧使用混淆。
3. 新地图只有 6 个动物 map、5 个背景 map；CAL/TEST 每边只有 2 个动物 map + 2 个背景 map，且每类/条件为几十帧。统计力有限，按 map/sequence 报告比按帧总数更重要。
4. `moving` 组大多数实际静止（8.3% 序列质心跨度 >2 px）；不能用来证明运动/追踪鲁棒性。强运动新类仍需受控位移补采或课程之外的移动场景。
5. group wolf 的掩膜由 RGB 连通域派生；4 狼组在部分测试图失败（跳过）；遮挡/合并处不保证实例级完美。当前数据支持 group 训练/评估，但不是人工实例分割金标准。
6. `other` 修复后仍采用宽口径（所有非目标、非 wolf 类别、排除 player），但已按用户要求 **排除 rabbit、不把 rabbit 当负样本**，并将 **mooshroom 归入 cow**；修复后 72 个源类别、公开 2747 个 other。
7. 本地差分掩膜可能含阴影/漏掉部分身体；公开掩膜与本地掩膜质量不同。修复后的 box QA 见 [box_validation.json](box_validation.json)、[local_yolo02_fixed/](local_yolo02_fixed/) 下各 `*_box_qa.png`，公开见 [public6_fixed/box_qa.png](public6_fixed/box_qa.png)。
8. 本轮为 YOLO 02 新建权重/目录；YOLO 01 权重与实验未覆盖。
9. **热启动污染警告**：YOLO 01 已使用全部公开 10 个 scene；主对照从零，YOLO 01 仅保留为 legacy 基线，不用于初始化。

**本轮执行决定（用户已确认）**

- A/B 主对照**从零**；公开 scene 划分保持 7 train / 1 cal / 2 test，未下载新公开 shard，未再补采数据。
- `other` 排除 rabbit；mooshroom→cow；wolf 永远为非目标/不可主动攻击。
- A/B 预算 40×120×16；B 的 λ=0.5；固定 epoch 40 为主对照，同时保存 CAL 最佳权重。
- `moving` 保留，但按序列删除重复帧；其真实运动性弱的限制仍保留。
- TEST 仅在冻结后最终验证；控制器近距确认仍优先用逐物种框尺度校准；不运行课程 10 图测试，不接 DAPG。

## 8. 文件与复现

新增根目录：`experiments/hunt_20261214/native_128/yolo_02_prep/`。

核心产物：

- [fixed_data_manifest.json](fixed_data_manifest.json)、[box_validation.json](box_validation.json)、[split_manifest_fixed.csv](split_manifest_fixed.csv)、[split_manifest_fixed.json](split_manifest_fixed.json)、[DATA_FIX.md](DATA_FIX.md)
- [split_manifest.csv](split_manifest.csv)、[split_manifest.json](split_manifest.json)（修复前，保留追溯）
- [qa_summary.json](qa_summary.json)、[public6/manifest.json](public6/manifest.json)、[public6/counts.csv](public6/counts.csv)（原始）
- 修复后公开：[public6_fixed/manifest.json](public6_fixed/manifest.json)、[public6_fixed/box_qa.png](public6_fixed/box_qa.png)、`public6_fixed/sprites.npz`、`public6_fixed/backgrounds.npz`
- 修复后本地：`local_yolo02_fixed/9410–9415.npz`、各 `{seed}.json`、各 `{seed}_box_qa.png`；原始 `local_yolo02/` 保留
- 原始 `public6/`、`local_yolo02/`、`local_yolo02_bg/` 均未覆盖
- [CONTROLLER_DESIGN.md](CONTROLLER_DESIGN.md)
- 训练目录 `native_128/yolo_02/`；预检 `native_128/yolo_02/preflight.json`；实时日志 `logs/hunt_yolo_02_ab.log`；监督窗口文案/脚本见 `experiments/hunt_20261214/watch_yolo02.ps1`
- 采集/QA 日志：`logs/yolo02_collect_9410.log`、`logs/yolo02_collect_9410_v2.log`、`logs/yolo02_collect_animals_rest.log`、`logs/yolo02_collect_bg_9420.log`、`logs/yolo02_collect_bg_rest.log`、`logs/yolo02_moving_9410.log`、`logs/yolo02_moving_rest.log`；修复/验证日志 `logs/yolo02_repair.log`、`logs/yolo02_validate_fixed.log`、`logs/yolo02_preflight.log`

脚本：

- 数据盘点/公开提取：[audit_public.py](audit_public.py)、[audit_public_scenes.py](audit_public_scenes.py)、[prepare_public6.py](prepare_public6.py)
- 本地补采：[collect_yolo02_animals.py](collect_yolo02_animals.py)（已修复坐标 bug）、[collect_yolo02_bg.py](collect_yolo02_bg.py)、[collect_yolo02_moving.py](collect_yolo02_moving.py)（原框逻辑正确）
- 修复/验证：[repair_yolo02_data.py](repair_yolo02_data.py)、[validate_fixed_yolo02.py](validate_fixed_yolo02.py)、[review_boxes_yolo02.py](review_boxes_yolo02.py)、[build_split_manifest_fixed.py](build_split_manifest_fixed.py)
- 训练：[yolo02_data.py](yolo02_data.py)、[yolo02_model.py](yolo02_model.py)、[yolo02_eval.py](yolo02_eval.py)、[train_yolo02_ab.py](train_yolo02_ab.py)
- 划分/QA 原始脚本：[build_split_manifest.py](build_split_manifest.py)、[qa_yolo02.py](qa_yolo02.py)、[review_local_yolo02.py](review_local_yolo02.py)、[review_local_bg.py](review_local_bg.py)
- 旧资源盘点：[audit_existing.py](audit_existing.py)

复现顺序（公开提取用 Dofbot Windows Python；其余用 WSL 的 `activate_mc.sh`，采集严格串行）：

```powershell
# Windows; no network
D:\Dofbot_2026_conda\python.exe experiments\hunt_20261214\native_128\yolo_02_prep\prepare_public6.py
```

```bash
# WSL, one process at a time (collection, repair, validation, preflight)
python experiments/hunt_20261214/native_128/yolo_02_prep/collect_yolo02_animals.py
python experiments/hunt_20261214/native_128/yolo_02_prep/collect_yolo02_bg.py
python experiments/hunt_20261214/native_128/yolo_02_prep/collect_yolo02_moving.py
python experiments/hunt_20261214/native_128/yolo_02_prep/repair_yolo02_data.py
python experiments/hunt_20261214/native_128/yolo_02_prep/review_boxes_yolo02.py
python experiments/hunt_20261214/native_128/yolo_02_prep/validate_fixed_yolo02.py
python experiments/hunt_20261214/native_128/yolo_02_prep/build_split_manifest_fixed.py
python experiments/hunt_20261214/native_128/yolo_02_prep/train_yolo02_ab.py --check
```

正式训练通过可见监督窗口启动（单进程 A→B 串行）：`experiments/hunt_20261214/watch_yolo02.ps1`，日志 `logs/hunt_yolo_02_ab.log`。预检输出 `native_128/yolo_02/preflight.json`；训练输出 `native_128/yolo_02/A/`、`B/`。TEST 不在此阶段运行。**未接入 DAPG、未运行课程 10 图测试。**
