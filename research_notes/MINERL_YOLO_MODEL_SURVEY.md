# MineRL 与 Minecraft 现成 YOLO 模型调研

日期：2026-12-18  
范围：只做外部资料调研，没有改动现有 YOLO 02 权重、训练数据、控制器或生存流程。  
调研对象：官方 MineRL / AIcrowd 榜单、MineRL BASALT 公开代码、Hugging Face、Kaggle、Roboflow 以及几条公开的 Minecraft 物件检测项目。

## 0. 结论先行

1. **官方 MineRL 没有“YOLO 目标检测模型排行榜”或可直接下载的 YOLO 检测权重。** 官方榜单评的是 Agent：MineRL Diamond 按任务 reward（如 2021 年 research track 第一名 X3 为 76.970），MineRL BASALT 2022 按人工偏好评出的 TrueSkill 分数排名；不是按 mAP 或 YOLO 权重排名。  
2. **MineRL BASALT 2022 第一名 GoUp 确实用了微调 YOLOv5 检测动物。** 这是同学可能看到的“MineRL + YOLO”来源。代码开源，但公开仓库里**没有训练好的动物检测 `.pt`**；只有 YOLOv5 代码、模型配置和若干辅助权重。  
3. GoUp 的 `AnimalDetector` 代码把类别写死为 **`cow, duck, flower, people, pig, rabbit, sheep`**：**没有 chicken，也没有 wolf**；包含我们项目明确排除的 rabbit/people，以及 flower。**不能直接映射到我们的六类 `cow, pig, sheep, chicken, wolf, other`。**  
4. 其他“YOLO/Minecraft”资源更适合当数据或参考，不是可直接替换的现成模型：Kaggle 87 类 YOLO 数据集没有核实到公开训练权重；Roboflow 的 Minecraft YOLOv11 是托管推理模型；Hugging Face 上公开带权重的 Minecraft 检测器是 **RF-DETR**（不是 YOLO），且它很可能已经训练过我们公开留出场景，污染公平评估。  
5. **建议**：不要把现有六类 YOLO 02 换成某个 MineRL/公开模型。若要做外部对照，可以用 Kaggle 87 类数据训练一个 YOLO，或把 GoUp 的 YOLOv5 代码当作架构/状态机参考；但这都不是“直接搬权重”。如果同学能给出具体排行榜 URL，可以再核对一次。

## 1. 官方 MineRL 到底有什么

### 1.1 官方文档与观测

- MineRL 是面向 Minecraft 的 Gym 接口与环境/人类玩法数据集；官方文档给出的通用观测是 RGB `pov`，**没有对象边界框或实例掩膜标签**。当前的通用文档是 `pov: Box(0,255,(360,640,3))`；较早版本为 64×64×3。
- 我们项目的 `native_128` 是本地自建数据；不是 MineRL 排行榜提供的 128×128 有标注数据。
- MineRL 官方文档中列出的前几届比赛项目是 ObtainDiamond、BASALT 四任务等，提交和排名对象都是 Agent 策略。

### 1.2 官方榜单

- **MineRL Diamond 2021**：AIcrowd 的 leaderboard 以任务 Reward/TrueSkill 为主；例如 research track 第一名 X3 的 reward 是 76.970。  
- **MineRL BASALT 2022**：官方说明由人工对 Agent 生成的视频进行 pairwise 判断并计算 TrueSkill；榜单页面提供的是 Agent 分数和任务视频，不是 YOLO 检测器结果。官方也提供 OpenAI VPT 基础模型供参赛者微调。  
- 因此，如果同学说的“公开开放的模型排行榜”是 MineRL 官方榜单，那么**它是 Agent 排行榜，不是 YOLO 模型库**。

## 2. GoUp：MineRL BASALT 2022 的 YOLOv5 来源

- 官方赛事页确认 BASALT 2022 主赛道第一名是 **GoUp**。回顾论文写明：GoUp 把每个任务拆成脚本和机器学习两部分，识别目标时训练了分类器和目标检测器；CreateVillageAnimalPen 任务中使用**微调 VPT + 微调 YOLOv5 动物检测器 + 微调 MobileNet 平面检测器 + 有限状态机**。这解释了“MineRL 上有 YOLO”的说法从何而来。  
- 回顾论文还写明动物检测器使用了 **约 4k 张人工标注图像**。这些图像和训练后的 `.pt` 未在当前公开 GitHub 仓库中提供。

### 2.1 代码中的类别和权重现状

- 公开代码中的 `AnimalDetector.animal_class` 是 `['cow', 'duck', 'flower', 'people', 'pig', 'rabbit', 'sheep']`。
- 仓库中的 `animal_detector.yaml` 也给出 `names: ['cow', 'duck', 'flower', 'people', 'pig', 'rabbit', 'sheep']`，`nc: 7`。
- 仓库中的 `run_agent.py` 期望路径是 `train/animal_detector.pt` 和 `train/animal_detector.yaml`；`animal_detector.py` 示例期望 `./resources/best_m.pt`。我检查了当前公开仓库的 `train/`、`animalpen/resources/`、`hub/checkpoints/` 和 releases：**没有 `animal_detector.pt` 或 `best_m.pt`**；release 列表为空。
- `hub/checkpoints/yolov5s.pt` 是通用 YOLOv5s COCO 权重（80 类），不是这 7 类动物检测器。也就是说，这个公开仓库提供的是训练/推理代码，而不是可下载的 MineRL 动物检测权重。
- 仓库代码许可证是 MIT；但它包含的 YOLOv5 上游代码/工具受 Ultralytics 许可约束，不能只看仓库顶层 LICENSE。

### 2.2 对我们的兼容性

- BASALT 2022 的 AnimalPen 官方任务描述允许的动物是 **chickens, cows, pigs, sheep 或 rabbits**。因此 GoUp 的类别里有 rabbit 不奇怪。但我们的项目规则明确：**rabbit 暂时排除，不能当负样本**。
- GoUp 的类别里**没有 wolf**，也没有把“其他动物/其他物”统一成 other；这对我们最重要的 wolf 非目标约束和六类任务不兼容。
- 代码里出现 `duck` 而非我们需要的 `chicken`。除非确认 `duck` 是数据集标注时对 chicken 的误名（我未找到公开证据），否则不能假设它能检测鸡。
- 输入预处理为 resize 到 640×640，环境是 MineRL 版本；我们当前是本地 Minecraft 1.11.2、native_128 的受控图。直接用于我们的图像会产生明显域差。
- 该模型还检测 `people` 和 `flower`，而我们需要把 player 排除、也没有 flower 目标；需要额外过滤，不能直接把 7 类 head 当成 6 类 head。

**判断：GoUp 的代码是有价值的 MineRL/目标检测参考，但不是“直接搬到项目”的六类 YOLO 权重。**

## 3. 社区其它 MineRL YOLO 使用

- `csupika/basalt-2022-behavioural-cloning-baseline` 是 BASALT 2022 的社区行为克隆分支。它的 YOLO 是 **YOLOv8n-cls 分类模型**（权重路径为 `runs/classify/...`，训练脚本加载 `yolov8n-cls.pt`），用于 FindCave 等状态分类，不是目标检测，也不检测生物。
- 2021 BASALT 第一名 KAIROS 的公开论文/代码用的是整图状态分类器（论文明确说因 64×64 低分辨率没有用 YOLO 做部件检测），不是我们可用的 mob detector。
- 官方 BASALT 2022 基线是 OpenAI VPT 行为克隆模型，也不是 YOLO。

## 4. 其它可参考的公开 Minecraft 检测器/数据集

| 候选 | 类型 | 可用性 | 类别/数据 | 与我们的关系 |
|---|---|---|---|---|
| [OlleOltorp/minecraft-mobs](https://huggingface.co/datasets/OlleOltorp/minecraft-mobs) + [rfdetr-minecraft-mobs](https://huggingface.co/OlleOltorp/rfdetr-minecraft-mobs) | **RF-DETR Large**（不是 YOLO） | 公开权重；我们已在使用该数据集（见下） | 49,861 图；177,312 个标注；88 类（87 mob + player），带 box+mask；训练 split 39,158，test 5,583；权重 CC BY-NC 4.0 | 类别可映射到六类，但**训练 split 包含我们公开留出的那两个官方 train shard 中的场景 7/8/9**（我们的 public6 也来自同一官方 train split），不能用于公平的 public 留出评估；且模型大、不是 YOLO |
| [Kaggle Minecraft-Mobs - 300 Images per Mob](https://www.kaggle.com/datasets/pierreayfri/minecraft-mobs) | 87 类 YOLO 格式数据集（Minecraft 26.1.2） | 数据集公开（765 MB）；有 [YOLOv8n notebook](https://www.kaggle.com/code/danasydyk/yolov8n-minecraft-mobs-detection-map50-0-95)，mAP50=0.95 是该 notebook 的自报结果；**未核实公开 `.pt`** | ~27,400 张截帧，512×288，GPL-3，87 类，包含 cow/chicken/pig/sheep/wolf，也包含 rabbit 等 | 可用作训练/预训练数据；不是现成模型，且版本/渲染域、标注协议、GPL-3 需审查 |
| [Roboflow Minecraft Mob Detection](https://universe.roboflow.com/workspace-xxnir/minecraft-mob-detection-lrdet) | YOLOv11 托管推理 | 通过 Roboflow API 使用；未见可直接执行的开放离线权重 | 1,094 张图；示例类别/API 提示覆盖不完整，需确认；许可/权重未公开确认 | 非 MineRL；不能当本项目可离线部署的直接权重 |
| [twoturtles/minecraft-mobs](https://huggingface.co/datasets/twoturtles/minecraft-mobs) + [minecraft-fcos](https://huggingface.co/twoturtles/minecraft-fcos) | 数据集 + FCOS 模型（不是 YOLO） | 数据集 MIT；模型链接公开 | 约 400 张图，9 类（chicken/cow/creeper/enderman/pig/sheep/skeleton/spider/zombie）；无 wolf | 旧、小、缺 wolf；不是六类 YOLO |
| [MobBox](https://kimjee.github.io/MobBox/final.html) | 学生项目 YOLOv3（Malmo） | 代码/报告公开，权重未确认 | chicken/cow/pig/villager 4 类；小规模 | 太窄，缺 sheep/wolf/other |
| OreFinder / player detection 等 | 专用 YOLO | 单任务 | ores 或 only player | 不是 mob 六类检测器 |

> 当前公开数据出处：我们 `public6` 的 manifest 明确记录 source 为 `https://huggingface.co/datasets/OlleOltorp/minecraft-mobs`，revision `be74c8480a9c67adcedf44facd58d556e34c08d3`，且使用的两个 shard 的官方 split 为 `train`。因此上述 RF-DETR 基线按官方 39,158 图 train split 训练时，极可能已见过我们的公开 scene 7/8/9；若拿它评测我们的公开留出，将是泄漏，不是独立验证。

## 5. 有没有可以直接用的？

**没有找到可以直接复制进现有项目的 MineRL/公开六类 YOLO 权重。**

- 官方 MineRL 没有 YOLO 检测模型库；
- GoUp 有 YOLOv5 检测思路和代码，但没有公开训练好的 animal detector，且类别缺 chicken/wolf、包含 rabbit/people/flower；
- Kaggle 87 类数据集可以训练 YOLO，但没有核实到公开权重，也不是 MineRL 竞赛产物；
- 唯一有公开权重、且直接对应我们公开数据的是 RF-DETR，但它是另一种架构、不是 YOLO，并存在公开留出污染。
- 我们自己的 YOLO 02 是当前三个来源中唯一直接用本地 1.11.2 目标域、六类、固定预算和固定评测协议训练出来的模型；在没有干净对照之前，不应被外部模型替换。

## 6. 建议的下一步

1. 先向同学确认“排行榜”的准确 URL/截图。若指 MineRL BASALT 2022，答案是该榜是 Agent 榜；GoUp 用了 YOLOv5，但权重不公开。
2. 若想做“外部 YOLO”对照，优先验证 **Kaggle 87 类 YOLO** 是否能导出公开 `.pt`，再评估重映射到六类和许可；这是训练资源，不是即插即用模型。
3. 若只是要一个更强但非 YOLO 的外部检测器，可以研究 RF-DETR，但它只能用于我们**本地 1.11.2 受控图**的独立评估，不能拿来声称公开 scene 7/9 独立；而且需要评估 CPU 依赖和 CC BY-NC 限制。
4. 继续保留 YOLO 02 作为本地主模型；外部模型最多作为 teacher/初始化或额外数据源。

## 7. 主要来源

- MineRL 文档（观测空间、环境）：<https://minerl.readthedocs.io/en/latest/environments/index.html>
- MineRL BASALT 2022 官方赛事/榜单：<https://www.aicrowd.com/challenges/neurips-2022-minerl-basalt-competition> 与 <https://www.aicrowd.com/challenges/neurips-2022-minerl-basalt-competition/leaderboards>
- MineRL Diamond 2021 官方榜单：<https://www.aicrowd.com/challenges/neurips-2021-minerl-diamond-competition/leaderboards>
- MineRL BASALT 2022 回顾（含 GoUp 的 YOLOv5 使用说明、人工评测与榜单表）：<https://ar5iv.labs.arxiv.org/html/2303.13512>
- 官方 BASALT 2022 行为克隆基线（VPT）：<https://github.com/minerllabs/basalt-2022-behavioural-cloning-baseline>
- GoUp 代码仓库：<https://github.com/gomiss/neurips-2022-minerl-basalt-competition>
  - animal detector code：<https://github.com/gomiss/neurips-2022-minerl-basalt-competition/blob/main/animalpen/animal_detector.py>
  - classes YAML：<https://github.com/gomiss/neurips-2022-minerl-basalt-competition/blob/main/hub/checkpoints/animal_detector.yaml>
  - weights directories：<https://github.com/gomiss/neurips-2022-minerl-basalt-competition/tree/main/train>、<https://github.com/gomiss/neurips-2022-minerl-basalt-competition/tree/main/hub/checkpoints>
- 社区 BASALT YOLOv8 分类基线：<https://github.com/csupika/basalt-2022-behavioural-cloning-baseline>
- OlleOltorp Minecraft Mobs 数据集/模型：<https://huggingface.co/datasets/OlleOltorp/minecraft-mobs>、<https://huggingface.co/OlleOltorp/rfdetr-minecraft-mobs>
- Kaggle 87 类 YOLO 数据集：<https://www.kaggle.com/datasets/pierreayfri/minecraft-mobs>（API 元数据 license=GPL 3）
- Roboflow Minecraft Mob Detection：<https://universe.roboflow.com/workspace-xxnir/minecraft-mob-detection-lrdet>
- 我们的数据来源记录：`experiments/hunt_20261214/native_128/yolo_02_prep/public6_fixed/manifest.json`
