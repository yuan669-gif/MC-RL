# Minecraft 生存智能体运行指南

以下命令均在 WSL Ubuntu 的 Bash 终端执行。项目路径为 ~/mc_hw。
在 WSL 终端只需执行：
bash ~/mc_hw/run_all.sh
自动完成：启用环境 → 采集示范 → BC → PPO → 10 种子评测 → 回放生成。

结果保存到 ~/mc_hw/runs/full_run/。脚本已通过替身环境的完整流程验证，README 也已更新。

按 Ctrl+C 停止后，重新执行同一命令即可：
- 已完成阶段自动跳过。
- 未完成阶段先归档，再从该阶段开头重跑；不会自动从中间权重续训。
保持终端开启、电脑不休眠即可

## 环境

已创建独立环境 ~/.local/share/mamba/envs/mc：Python 3.8.20、OpenJDK 8、CPU PyTorch 2.4.1、NumPy 1.24.4、Gym 0.17.3、MineRL 0.4.4，以及 requirements.txt 中的其他依赖。已安装项目的 NumPy 兼容补丁。

每次打开新终端先执行：

```bash
cd ~/mc_hw
source activate_mc.sh
which python
python --version
java -version
```

启用脚本设置当前终端的 PATH 和 JAVA_HOME，不修改系统 Python。当前使用 WSL 图形显示连接，未安装 Xvfb。

验证：

```bash
python -m pip check
python -m unittest discover -s tests -v
```

已有验证结果：无依赖冲突；47 项离线测试中 46 项通过、1 项可选测试跳过；真实 Minecraft 已完成 8 个决策步试运行。

## 完整运行流程

依次执行，每一步结束后再执行下一步。当前约 15 GiB 内存，先用单实例，不直接采用代码默认的 8 个实例。

### 1. 采集专家示范

```bash
python scripts/mcrl.py demo \
  --env minerl --num-envs 1 \
  --steps 10000 --run runs/demo正式
```

输出 runs/demo正式/demo_0.npz。steps 是每个环境的决策步数，默认每个决策重复 8 个游戏步。训练种子默认 1000–1999。10000 为初始采集预算，可增加；此前短试运行数据不足以替代正式示范。

### 2. 行为克隆预训练

```bash
python scripts/mcrl.py bc \
  --device cpu --demos runs/demo正式/demo_0.npz \
  --epochs 20 --run runs/bc正式
```

输出 runs/bc正式/bc.pt 和 bc_history.json。

### 3. PPO 训练

```bash
python scripts/mcrl.py ppo \
  --env minerl --device cpu --num-envs 1 \
  --init runs/bc正式/bc.pt \
  --total-ticks 2000000 --run runs/ppo正式
```

使用默认分阶段课程与模仿辅助损失。total-ticks 是本次游戏刻预算，不是决策步数或秒数。200 万刻不保证学会完整任务，应根据评测决定是否继续训练。

输出：

- last.pt：每 10 次更新保存一次，正常结束时也保存。
- best.pt：满足模型选择条件且成绩提升时保存，可能暂未生成。
- log.txt、metrics.jsonl、config.json：日志、指标和配置。
- dashboard.html：正常完成命令后生成的仪表盘。

另开终端看日志：

```bash
tail -f ~/mc_hw/runs/ppo正式/log.txt
```

在查看日志的终端按 Ctrl+C 只会结束 tail，不会停止训练。

### 4. 固定 10 种子评测

```bash
python scripts/mcrl.py eval \
  --env minerl --agent policy \
  --checkpoint runs/ppo正式/last.pt \
  --workers 1 --record --run runs/eval正式
```

不指定 seeds，即使用作业的 10 个固定评测种子。若已有 best.pt，可替换 checkpoint 并使用新的评测目录进行比较。

### 5. 回放与报告

```bash
python scripts/mcrl.py render --run runs/eval正式
```

命令打印 HTML 回放路径。评测报告默认在 runs/eval正式/eval_policy.json。在项目目录执行 `explorer.exe .` 可从 Windows 文件管理器查找并打开 HTML。

## 长时间后台运行

保持电脑唤醒。后台运行可避免单纯关闭终端造成的挂断，但不能跨电脑重启或 WSL 关闭继续运行。

用独立进程组启动，便于控制整个任务：

```bash
cd ~/mc_hw
source activate_mc.sh
mkdir -p runs/ppo后台
setsid nohup python -u scripts/mcrl.py ppo \
  --env minerl --device cpu --num-envs 1 \
  --init runs/bc正式/bc.pt \
  --total-ticks 2000000 --run runs/ppo后台 \
  > runs/ppo后台/console.log 2>&1 < /dev/null &
echo $! > runs/ppo后台/launcher.pid
```

核对进程和进程组、查看日志：

```bash
ps -o pid,pgid,args -p "$(cat runs/ppo后台/launcher.pid)"
tail -f runs/ppo后台/console.log
```

通常 PID=PGID。以下负进程组操作仅适用于确认 PID=PGID 的上述独立启动方式；操作前确认目标仍为本次任务，避免使用过期 PID。

## 暂停、停止与重启

### 短暂暂停及继续

不建议对普通前台命令直接 Ctrl+Z：Python、工作进程与 Java 不一定一起暂停，可能触发通信超时。

上述后台任务可整体暂停及恢复：

```bash
# 暂停
kill -STOP -- -"$(cat runs/ppo后台/launcher.pid)"
# 恢复
kill -CONT -- -"$(cat runs/ppo后台/launcher.pid)"
```

暂停仍占内存，不能跨电脑重启保存状态。长时间暂停仍可能导致通信超时，长期中断更适合从检查点重新启动。

### 停止

最稳妥的是让训练预算自然结束，保存最终模型。需要提前停止，先检查最近的检查点：

```bash
ls -lh --time-style=long-iso runs/ppo正式/last.pt
```

前台训练在原训练终端按 Ctrl+C。当前没有专门的中断保存机制，不保证此时保存最新进度，可能丢失最近检查点之后的训练。

后台任务先核对进程组，若处于暂停状态先恢复，再终止：

```bash
kill -CONT -- -"$(cat runs/ppo后台/launcher.pid)"
kill -TERM -- -"$(cat runs/ppo后台/launcher.pid)"
```

这些终止操作同样不能保证最终保存。检查残留游戏进程：

```bash
ps -eo pid,pgid,args | grep '[M]almoMod'
```

不要使用泛化的 pkill java，以免停止其他程序。

### 从 PPO 检查点重新启动

启用环境，使用新的输出目录，保留旧模型和日志：

```bash
cd ~/mc_hw
source activate_mc.sh
python scripts/mcrl.py ppo \
  --env minerl --device cpu --num-envs 1 \
  --init runs/ppo正式/last.pt \
  --total-ticks 1000000 --run runs/ppo续训01
```

**当前实现只加载模型权重，不是完整断点续训。** 优化器、奖励归一化统计、随机状态、课程统计、更新次数和游戏刻计数重新初始化，世界和回合也重新开始。1000000 是此次新增预算，不是累计目标。

默认从课程阶段 0 开始；需要时可依据原日志与任务配置设置 --start-stage。后续评测应指向续训目录的模型。不要覆盖已有运行目录。

### BC、示范采集与评测中断

- BC 在命令完成后才写出 bc.pt，中途停止可能没有可用模型。已有模型可用下例继续拟合，优化器和轮数重新开始。
- 示范采集不要假设 Ctrl+C 会保存完整 npz。可分多个较短批次，使用不同目录和 seed，之后把多个 npz 一起传给 --demos。
- 评测没有自动恢复未完成种子的机制。正式评测建议在新目录重新运行完整 10 种子。

```bash
python scripts/mcrl.py bc \
  --device cpu --demos runs/demo正式/demo_0.npz \
  --init runs/bc正式/bc.pt \
  --epochs 10 --run runs/bc续训01
```

## 常见检查

- 每个新终端先 source activate_mc.sh，用 which python 核对解释器。
- Minecraft 启动需要等待客户端及世界就绪，日志可能暂时不刷新。
- 当前安装 CPU 版 PyTorch，使用 --device cpu。
- NumPy 别名、Gym 精度等警告不等于运行失败，查看最终退出码和 traceback。
- 运行中避免修改依赖；以完整评测报告判断策略效果。
## 一键执行（推荐）

无需手动启用环境，在 WSL 终端执行：

```bash
bash ~/mc_hw/run_all.sh
```

自动执行：启用环境 → 示范采集 → BC → PPO → 默认 10 种子评测 → HTML 回放。默认单环境、CPU、10000 示范决策步、20 轮 BC、200 万 PPO 游戏刻。评测统一使用 PPO 最终的 last.pt，输出保存至 ~/mc_hw/runs/full_run。

脚本每阶段保存 console.log，失败即停止，成功写入 .done。重新执行同一命令会跳过已完成阶段。未完成阶段会归档到 *_interrupted_* 目录并从头重跑；这不是从最近模型自动续训。已有阶段产物不要手动移动或删除。需要从 PPO 权重继续训练，请使用前文的手动 --init 流程。

Ctrl+C 停止后可再次执行相同命令。不要将 Ctrl+Z 当作可靠暂停方式。脚本默认前台运行，保持终端及电脑唤醒。

新的一轮实验指定新目录：

```bash
bash ~/mc_hw/run_all.sh runs/experiment02
```

可用环境变量调整预算（同一输出目录重新执行时必须保持相同配置）：

```bash
DEMO_STEPS=20000 BC_EPOCHS=30 TOTAL_TICKS=4000000 \
  bash ~/mc_hw/run_all.sh runs/experiment03
```

支持 ENV_KIND、NUM_ENVS、DEMO_STEPS、BC_EPOCHS、TOTAL_TICKS、DEVICE、EVAL_WORKERS。相同目录由文件锁保护，禁止同时运行。修改配置请使用新目录。终端查看帮助：

```bash
bash ~/mc_hw/run_all.sh --help
```

快速检查整个流程（仅替身环境，不用于正式训练）：

```bash
ENV_KIND=mock DEMO_STEPS=64 BC_EPOCHS=1 TOTAL_TICKS=2048 \
  bash ~/mc_hw/run_all.sh runs/quick_mock
```
