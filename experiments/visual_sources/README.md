# Minecraft 离线视觉数据

本目录是训练材料。运行策略不读取地图种子、方块 ID、掩码、真实距离或调试信息。未替换现有检测器，未启动训练。公开数据整理无游戏步数。另有[近景受控采集和 GPU 预检](CLOSE_AND_GPU.md)，采集步数单独记录。原始数据和第三方素材不随作业代码提交。

## 可用数据

| 文件 | 用途 | 本次核验的快照 |
|---|---|---|
| [yolo_trunk/data.yaml](yolo_trunk/data.yaml) | 单类 trunk，PNG 与标准 YOLO 归一化 xywh，按清单加载 | 训练 1838 张，1574 张有原木，3403 个框。验证 185 张，留出 180 张 |
| [trunk_expanded/summary.json](trunk_expanded/summary.json) | 本地检测器格式，配套 frames.npy、manifest.json | 原训练 524 张，人工复核公开图 89 张，自动筛选 1225 张。原始划分、标签与像素摘要未变 |
| [animals_visible_train.json](animals_visible_train.json) | 同名 npz 里有 im、kind、red、box、source，训练局部物种和受击判断 | 10 个公开分片共 10527 张源图，导出 3733 个公开目标和 440 个本地目标，合计 4173 个。受击猎物 268 个，受击马和狼 11 个 |
| [近景补采报告](yolo_close/report.json) | 十张非评测地图，7 类，独立训练包 | 5197 张，训练 3640，验证 517，留出 1040 |
| [course_optional.json](course_optional.json) 与 [regions_optional.json](regions_optional.json) | 对应 npz 里的区域标签，坐标为 128×128 上的左、上、右、下，右下边界不含 | 43 张截图，包括南瓜 15、岩浆 8、受击猪 11、受击马 8 和普通马 1 |
| [twoturtles_prey](twoturtles_prey) | 单独的四类物种 YOLO 框，顺序 cow、pig、sheep、chicken。没有受击状态 | 已核验并导出 188 张正例图、235 个框 |

这些数量不能直接相加。区域图可能包含其他未标物体，动物阵列按目标记录，同图多目标可能对应相同画面。区域标签只用于目标裁剪、局部分类和误判回放。南瓜和岩浆标的是可见区域，可包含相邻同类方块。课程画面来自 11、47、211、307、401，完全独立于上面默认训练集。若决定加入，需披露接触过的地图，不能再将相同种子的成绩解释为独立泛化能力。

## 采集、校验与转换

* [OlleOltorp / Minecraft Mobs](https://huggingface.co/datasets/OlleOltorp/minecraft-mobs) 适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。保留[版本及文件摘要](sources.json)。只用训练分片，按可见实例掩码裁剪、缩放并生成检测框。先排除过暗、过小、不可见和群体标签，再要求 hurt_flash 目标在缩放后掩码内有至少 15 个明显偏红的像素。未通过筛选的受击目标不改标为正常。受击标签是追踪线索，不能单凭红色判可食用。未筛选版本保存在 animals_train。受控本地画面 9910、9911 训练，9912 验证，9913 仅作历史诊断。红闪来自攻击前后颜色变化，仍可能有噪声。
* [shinohararin / Minecraft Raytrace](https://huggingface.co/datasets/shinohararin/minecraft-raytrace) 标注为 MIT，使用自然光画面及可见方块网格。按树种和同一竖直列合并命中点，生成方形视野，排除尺寸过小、遮挡严重、过暗和重叠过多的候选。网格有量化误差，邻近视角有相关性。新版本游戏的材质、视野、遮挡和课程环境有差异。按来源隔离，全部只用于训练。负的 seed 用作离线来源分组编号，原始 capture 标识另存。岩浆、南瓜等只进入候选清单，未经复核不并入训练。
* [twoturtles / Minecraft Mobs](https://huggingface.co/datasets/twoturtles/minecraft-mobs) 标注为 MIT。按 COCO 类名选图，核验原图 SHA-256，转换为 YOLO 格式。只适用于四类猎物检测，普通马和狼仍须保留专门的保护逻辑。
* Roboflow 的 [Minecraft Tree Detection](https://universe.roboflow.com/minecrafttreedetection/minecraft-tree-detection-qrp0d-khzkx) 和 [Minecraft Object Detection](https://universe.roboflow.com/dataset-4qzfw/minecraft-object-detection-lb4tj) 均标注 CC BY 4.0。两套共列出 549 和 240 张，实际每类数量待查。导出需要账号授权，目前未计入本地数量。拿到 YOLOv8 检测格式 ZIP 后，运行 import_yolo.py 加文件路径。脚本仅读取训练部分，将六类原木映射为 trunk，忽略整树标签，分开处理南瓜、西瓜、岩浆和岩浆块，生成复核图，不直接合并。已用测试 ZIP 验证解析。
* [OpenBlock 采木轨迹](https://huggingface.co/datasets/OpenBlock-Team/Minecraft-ChopTree) 提供 50 局动作与目标状态。数据说明没有列出 RGB 图像列，可以辅助分析采木动作顺序，暂不计入检测样本。

## 运行记录

[后台整理日志](expand.log)及[错误输出](expand.err)记录下载接续和转换。[COCO 日志](coco.log)按进度记录。partial 文件均不参与训练，下载失败会在接续时重试，校验失败停止使用该分片。队列目标为 10 份动物训练分片和 18 份方块分片。不要同时启动第二个整理任务。每轮合并后以 trunk_expanded/summary.json 为准。yolo_trunk 是单独导出的快照，重新导出可以同步最新清单。

从项目根目录运行以下命令。第一条用于已有队列退出后断点续办，第二条只导出最新树干快照，切换机器后重新执行以更新 YAML 绝对路径。

```powershell
& D:\Dofbot_2026_conda\python.exe -u -B experiments/visual_sources/expand.py
& D:\Dofbot_2026_conda\python.exe -B experiments/visual_sources/export_yolo.py
```

原有两个训练分片与受控样本保留在 experiments/hunt_20261214/native_128。重做人工标注页面时按顺序运行 prepare.py、review.py、finalize.py、regions.py，再运行 consolidate.py。人工标注索引依赖原始分片顺序及历史录像，改动来源后须复核。抽查图包括[公开树干](expanded_review.png)、[受击候选](flash_review.png)、[课程区域](course_check.png)和[橙色区域](orange_check.png)。

## 下一轮对照

保持旧权重、相同验证地图及动作控制器。先比较原始树干集与加入公开数据的版本，单列细树、白桦、边缘遮挡、第一帧强检测、背景误报。公开近似框在每批中先占约四分之一，避免压过 MineRL 本地标签。受击模块分别报告四类召回、马狼误判和岩浆误避让。若训练用了课程画面，单列该实验，默认对照保持排除课程图。
