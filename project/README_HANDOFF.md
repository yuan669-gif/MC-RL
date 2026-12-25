# Minecraft 小组作业交接

## 文件与当前状态
AI_homework/524030910030/524030910030 是当前提交版本；mc_hw 是开发工程。最新工作在 mc_hw/experiments/food_tools。两套代码均保留，勿误把开发实验直接当成最终提交。
采木采用已认可的 BC + 安全层，frozen/bc_wood_safety 为冻结成果。最终提交尚未集成新的狩猎方案。
保留的狩猎开发基线是 frozen/hunting_close_factor_02。最新实验 runs/hunting_close_factor_03 正常结束，但状态为 COMPLETE_NEEDS_CLOSE_FACTOR_IMPROVEMENT，尚未通过离线门槛，未执行动态追击测试。
第三轮验证集攻击判断精确率87.7%、召回率62.3%；独立留出集精确率87.0%、召回率39.2%。这些是离线可攻击标签指标，不是真实攻击命中率。距离识别已有提升，瞄准、攻击判断与漏检仍需优化。

## 安装环境
在 Windows 的 WSL Ubuntu 内解压运行，不建议直接用 Windows Python。保留目录结构，将压缩包解压到 Linux 主目录，例如 tar 不适用本ZIP，请使用 unzip：

    cd ~
    unzip /mnt/c/Users/你的用户名/下载目录/MC_homework_handoff.zip

压缩包顶层有 AI_homework、mc_hw、environment 和 README_HANDOFF.md。
原环境 Python3.8、OpenJDK8、CPU PyTorch2.4.1、NumPy1.24.4、Gym0.17.3、MineRL0.4.4。environment 中保存实际 pip 包清单、conda 导出和兼容补丁；导出文件的原机器路径应按新机器修改。不是整个可直接启动的Python环境。
可先用 conda/mamba 创建 Python3.8 和 OpenJDK8 环境，再参考 requirements 与 pip 清单安装依赖。项目根目录附 MineRL Linux CPython3.8 wheel。environment/sitecustomize.py 是原环境使用的兼容补丁，请检查并放入新环境对应site-packages。
启用WSLg图形支持，先检查 python --version、java -version 和 python -m pip check。详细流程见 mc_hw/README.md 和提交目录README；其中旧的一键全流程不是最新狩猎续训入口，不要盲目启动。

## 路径迁移（必须）
原路径为 /home/nxz/mc_hw 和 /home/nxz/AI_homework。若新机器也以 /home/nxz 为主目录并保持层级，路径最容易兼容。
否则需修改 activate_mc.sh、实验run.sh、JSON里的绝对路径。部分.pt检查点也嵌套路径，不能只改JSON：
visual.pt 的 base_checkpoint 指向 runs/hunting_hard_terrain_01/weights/retained_detector.pt；navigation.pt 包含 baseline_checkpoint、mask_checkpoint、parent_checkpoint 等。全部历史实验已保留以避免遗漏依赖。
修改可信本项目检查点时使用 torch.load(..., map_location='cpu')，递归处理字符串中的旧项目路径，保存到新文件后验证加载；先保留原件。不要批量重写模型张量或不明文件。

## 查看与继续优化
在 food_tools 目录下：

    cat active_strategy.json
    cat runs/hunting_close_factor_03/status.txt
    cat runs/hunting_close_factor_03/training/result.json
    cat runs/hunting_close_factor_03/experiment.json

最新脚本：scripts/collect_factor_hard.py（小角度、距离边界样本），scripts/train_close_factor.py（三头模型训练），scripts/check_factor_data.py（数据覆盖检查），scripts/eval_close_factor.py（条件动态评估）。
模型：mc_rl/hunt_close_factor.py、mc_rl/hunt_factor_control.py。采样：mc_rl/hunt_hard_sampling.py。
训练数据在各实验 train/、validation/、holdout/；模型在 training/；运行代码快照在 runtime/。上一轮诊断在 runs/hunting_close_factor_02/error_audit/。
先用新环境运行：

    cd ~/mc_hw/experiments/food_tools
    python -m unittest discover -s tests -p test_close_factor.py -v
    python -m unittest discover -s tests -p 'test_*sampling.py' -v

继续实验要新建 runs/hunting_close_factor_04，复制需要的脚本和配置，更新所有输出路径与数据种子；不要直接重复运行03/run.sh覆盖训练产物。原脚本可作为流程模板。runtime 快照也需同步更新后才会运行新逻辑。
训练标签和诊断可以使用特权观察，但学生策略输入必须保持标准RGB及原有视觉特征。独立留出集不得用于选模。动态测试提供动物与木剑，不代表完整自然生存成绩。
建议下一步检查03的误报漏报和距离边界、瞄准标签；保留02、03对照，不继续只堆训练轮数。

## 打包说明
包含两个项目全部常规文件、历史实验、权重、数据和结果；排除了 .git、__pycache__、.pytest_cache、.pyc、Zone.Identifier。没有打包WSL系统和完整Python环境。环境清单另附。Windows外侧SHA256文件用于传输校验。
