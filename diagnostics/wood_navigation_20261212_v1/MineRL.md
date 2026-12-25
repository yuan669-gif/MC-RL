# MineRL 0.4.4 与这次作业的采木诊断

项目 [MineRL](https://minerl.io/) 起源于卡内基梅隆大学，见[官方项目介绍](https://github.com/minerllabs/minerl/blob/v0.4.4/docs/source/index.rst)与[原论文](https://arxiv.org/abs/1907.13440)。本机 WSL 的 `pip show minerl` 为 0.4.4。本次官网首页超时，下面的接口和任务条件从官方仓库的 v0.4.4 标签核对，版本提交 `ccc8c659d2b8e4737eda418593dee94c101c9ba3`。可从[版本文档](https://minerl.readthedocs.io/en/v0.4.4/)或[同版本源码](https://github.com/minerllabs/minerl/tree/v0.4.4)查阅。

| 官方资料 | 对本作业的意义 |
| --- | --- |
| [Navigate 入门](https://github.com/minerllabs/minerl/blob/v0.4.4/docs/source/tutorials/first_agent.rst)、[水面导航示例](https://github.com/minerllabs/minerl/blob/v0.4.4/tests/excluded/navigate_above_water_test.py) | 可以同时修改移动、跳跃与镜头。转向时持续按跳跃，避免换向时重新下沉。示例依赖指南针，不能照搬。这里用标准画面扫描岸线、树冠和自身位置变化来选路。 |
| [镜头定义](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/herobraine/hero/handlers/agent/actions/camera.py) | `camera` 顺序是俯仰增量、水平增量，单位为度。30° 是整个大转向宏的总量，不能每刻都转 30°。 |
| [Treechop 定义](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/herobraine/env_specs/treechop_specs.py) | 森林开局、自带铁斧，每获得一单位原木奖励 1，目标 64。它适合参考拾取事件，不代表随机出生、徒手寻树和游泳的难度。本项目短测仍按背包首木和三木统计。 |
| [Navigate 定义](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/herobraine/env_specs/navigate_specs.py) | 稠密奖励看向指定目标接近了多少，单纯走动不是进度。这里没有目标指南针；沿用离线绕行奖励，只有离开受阻点后持续进入新区域才返还部分惩罚，采集和水中恢复不参与。 |
| [动作聚类教程](https://github.com/minerllabs/minerl/blob/v0.4.4/docs/source/tutorials/k-means.rst) | 针对向量混淆版的示范动作分簇。当前已有具名宏，先统计本地示范里是否有“持续跳跃+转向”等组合，再决定是否需要扩展动作，不能直接加载其码本。 |

课程边界见 [作业说明](../../upstream/Homework2-Minecraft.md) 第五、七章。仅在单木诊断中开启显式脱困，保留原 BC、材质权重和 `chop_toward`。未下载训练集，未更新模型，未接入 DAPG。测试用原始出生记录配置环境，种子与指定坐标不是策略输入；不能把这个针对失败样本的复测当正式盲测。
