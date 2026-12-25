# YOLO 02 训练前数据修复记录（2026-12-17）

本文件记录 GPT 复核后、正式 A/B 训练前的修复。原始 `public6/`、`local_yolo02/`、`local_yolo02_bg/` 全部保留，训练只使用 `public6_fixed/`、`local_yolo02_fixed/`、`local_yolo02_bg/` 和旧 YOLO 01 本地训练图。

## 1. 坐标 bug 已确认并修复

- 原 `collect_yolo02_animals.py` 第 180 行：`x, y = np.where(m)`，导致静态帧 `object_box` 轴反转；`collect_yolo02_moving.py` 使用 `yy, xx = np.where(mask)`，boxes 原本正确。
- 独立扫描原始 9410–9415 NPZ 复现 GPT 的数字：**2381 个对象中 1171 个 box 与正确 box 不同，482 个 IoU<0.5，125 个旧 box 内没有任何目标 mask 像素**。
- 采集脚本已改为 `y, x = np.where(m)`。
- **没有对全部坐标做统一交换**；对修复版每个存活对象逐对象从 `object_mask` 重新生成半开区间 `[xmin, ymin, xmax+1, ymax+1]`。moving 组原框正确，也重新从 mask 生成后通过一致性检查。
- 修复版：[local_yolo02_fixed/](local_yolo02_fixed/)（六个 NPZ + JSON）。原始文件：[local_yolo02/](local_yolo02/)。

## 2. 类别调整

- 保留六类顺序 `cow, pig, sheep, chicken, wolf, other`；猎物 = cow/pig/sheep/chicken，wolf/other 为非猎物。
- 公开数据：`mooshroom` 13 个改为 `cow`（train 6、cal 2、test 5）；`rabbit` 44 个全部剔除（train 29、cal 1、test 14），不作为 other/负样本。修复版 [public6_fixed/](public6_fixed/)。
- 本地数据：rabbit 12 帧（6 图 ×2）全部剔除；`other` 中不再有 rabbit。修复版每个 split 的 other 为 28 个对象。
- wolf 始终保留为非目标；**每个 split 的受击 wolf 为 36 帧**，不计入受击猎物。
- **受击计数更正**：每个 split 的 204 帧受击汇总（`hit` 180 + `black_sheep_hit` 24）中，**受击猎物 = 168 帧**（五类 hit 中的 cow/pig/sheep/chicken 144 + 黑羊受击 24），**受击 wolf = 36 帧**。不是 204 帧全算猎物。

## 3. moving 保留并按序列降重

- 保留 `moving` 组；只删除**每个 moving 序列内部完全重复的图像帧**（保持组和序列），共删除 374 帧。
- 修复版 moving 帧数：train 246、cal 319、test 264（原始 397/398/408）。
- 修复版剩余同序列重复：39 帧/38 组，全部是 hit/black_sheep_hit 的 tick 0/1 同画面；moving 已无重复帧。不是跨 split 泄漏。

## 4. 修复后计数

| 类别 | train | cal | test |
|---|---:|---:|---:|
| cow | 274 | 141 | 144 |
| pig | 241 | 118 | 147 |
| sheep | 762 | 220 | 240 |
| chicken | 149 | 115 | 93 |
| wolf | 156 | 152 | 114 |
| other | 1927 | 329 | 575 |
| 对象合计 | 3509 | 1075 | 1313 |
| 背景图 | 1839 | 821 | 922 |

- 公开修复版：3341 sprites（train 2310 / cal 366 / test 665）；背景 1014（711/101/202）。
- 本地修复版：1941 帧、1995 个对象；按 split 638/709/648 个对象，618/689/634 帧。
- 公开修复版按类：cow 127、pig 141、sheep 183、chicken 103、wolf 40、other 2747。
- 旧 YOLO 01 训练数据未改：cow 54、pig 54、sheep 453、旧背景 768 帧。

## 5. 一致性检查与 QA

脚本 [validate_fixed_yolo02.py](validate_fixed_yolo02.py) 结果在 [fixed_data_manifest.json](fixed_data_manifest.json) / [box_validation.json](box_validation.json)：

- `public6_fixed` 3341 个存储 `box` 全部等于从 `mask` 生成的 box：**0 不一致**。
- `local_yolo02_fixed` 1995 个存储 `object_box` 全部等于从 `object_mask` 生成的 box：**0 不一致**。
- 旧 YOLO 01 训练 561 个对象没有存储 box，只有单掩膜；训练加载器在读取时从掩膜生成 box，因此同样不存在“存储框与掩膜不一致”。
- 无跨 train/cal/test 的相同图像哈希；无 rabbit；无 `mooshroom` 残留为 other。
- **可视化 QA**：`local_yolo02_fixed/9410_box_qa.png` … `9415_box_qa.png` 同时显示 mask 与修复后的实际 `object_box`；[public6_fixed/box_qa.png](public6_fixed/box_qa.png) 显示公开 box+mask。原始 QA 图继续保留在原始数据目录。
- 训练预检输出：[native_128/yolo_02/preflight.json](../yolo_02/preflight.json)。预检确认 A=237,854、B=237,960 参数，A/B 公共层初始权重逐张量相同，CAL=1876 帧 / 1075 对象 / 821 背景，C 盘余量 8.64 GiB，TEST 未加载。

## 6. 清单与哈希

- 修复版清单：[fixed_data_manifest.json](fixed_data_manifest.json)、[split_manifest_fixed.csv](split_manifest_fixed.csv)、[split_manifest_fixed.json](split_manifest_fixed.json)。
- 修复后公开 manifest：[public6_fixed/manifest.json](public6_fixed/manifest.json)；每个本地修复图：[local_yolo02_fixed/{seed}.json](local_yolo02_fixed/)。
- SHA-256（同时写入 `fixed_data_manifest.json`）：

| 文件 | SHA-256 |
|---|---|
| `public6_fixed/sprites.npz` | `080a9765a43f8ebe203963cfcb2a4fbadda5e347cf9fc4b5aa06ed3faa734298` |
| `public6_fixed/backgrounds.npz` | `f2fa6bb63fd14471162ae16dc939d6b40624216857794e300855e91c50a1fb0b` |
| `local_yolo02_fixed/9410.npz` | `d0d35d9bc73d7138f3d0acd09174c4779b07987c232296432020010cd978e3ee` |
| `local_yolo02_fixed/9411.npz` | `740341304eb9c5fcb42d98c2234b063eca38c0b71b1c1817028a6589e8636608` |
| `local_yolo02_fixed/9412.npz` | `be351c8009d05a23bf2e506605d12233cf71824b8cd67b306ac226fe43e9866a` |
| `local_yolo02_fixed/9413.npz` | `cfc7254045d2bae7a4edb4f8922b55fcbb860dc890dee3711253b16b2b1ff0d8` |
| `local_yolo02_fixed/9414.npz` | `33686fdcaffcbd01c01de8e0ba0a561c923a4c23e56950cedf6184645374f314` |
| `local_yolo02_fixed/9415.npz` | `54f582f62277d66db460726b913e6e7c7106e5300881a45b368aa1fa64816f45` |

`local_yolo02_bg/9420–9424.npz` 的 SHA-256 也已写入 `fixed_data_manifest.json`；这些背景数据未重采。

## 7. 训练与 TEST 记录

- 修复和预检通过后才启动正式训练；单进程 A→B 串行，CPU 2 threads，固定 40×120×16，A/B 相同 batch/增强/共享层初始权重，B aux λ=0.5。训练日志：`logs/hunt_yolo_02_ab.log`，`EXIT 0`。
- 训练只使用 CAL 选择阈值和最佳 epoch；阈值/最佳权重在 [FROZEN_SELECTION.json](../yolo_02/FROZEN_SELECTION.json) 冻结后才加载 TEST。最终结果和全部指标见 [TRAINING_REPORT.md](../yolo_02/TRAINING_REPORT.md)。
- 监督窗口脚本：[watch_yolo02.ps1](../../watch_yolo02.ps1)；训练输出：`native_128/yolo_02/`；TEST 表：`native_128/yolo_02/test_eval/`。
