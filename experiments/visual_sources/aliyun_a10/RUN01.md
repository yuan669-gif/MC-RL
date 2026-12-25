# A10 单卡训练记录

2026-12-22 18:24:23（上海）提交到 PAI DLC，任务 ID 为 `dlcnmhzwrsrv7ulw`。

- [用户日志](https://pai.console.aliyun.com/?regionId=cn-shanghai&workspaceId=1634833#/next/dlc/jobs/dlcnmhzwrsrv7ulw/logs?detailWorkspaceId=1634833)
- [私有 OSS 文件列表](https://oss.console.aliyun.com/bucket/oss-cn-shanghai/mc-a10-sh-e170565a93da/object)
- 使用一台 ecs.gn7i-c8g1.2xlarge，单卡 A10 24 GB，PyTorch 2.6.0，CUDA 12.6，驱动 550.127.08。最长运行 45 分钟，保留 0 分钟。提交页报价每分钟 0.1748 元，45 分钟计算费估算为 7.866 元。OSS 单独按量计费。
- 提交包为 `mc_a10.zip`，SHA-256 为 `e170565a93da3779d8968f7d1990cd98fb6944f496f949bc5aa1715ec06bb19d`。保留这份原包和对应的 `start.sh`，重新打包会改变校验值。
- 沿用 pi2_batch01 划分和初始化。原学校任务由用户单独管理。

| 顺序 | 模型 | 训练样本 | 验证样本 | 轮数 |
| --- | --- | ---: | ---: | ---: |
| 1 | wood03 | 1838 | 185 | 28 |
| 2 | hunt06 | 9580 | 1329 | 16 |
| 3 | close01 | 4024 | 709 | 42 |

查看用户日志里的 TRAIN、VAL、SAVED 和 DONE。第 1 轮、每 5 轮及末轮回写各自的 best.pt、last.pt 和 metrics.jsonl，文件名带模型前缀。退出时脚本将 train.log 和汇总包 weights.zip 写入私有桶 run01/。下载后核对三份指标的末轮和最佳权重，校验本地副本后再清理云端临时文件。
