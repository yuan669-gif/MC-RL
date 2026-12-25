正式评测已完成：4/10完整日夜，中位23659步。详情见frozen_bc_wood_v120_20261209/SUMMARY.txt。以下运行说明为启动时记录。

运行：frozen_bc_wood_v120_20261209
模型：3861aa6c68abe0752d9ef6b37c2719d518bd7cdd086b1011e2cacc7b1ddb0fd8
冻结副本：/home/nxz/mc_work/submission_frozen_20261209
官方版本：3add573f62ec1aad576012ef38c02cc73bac0edb（v1.2.0）
Windows克隆复制到Linux后有CRLF换行差异；git diff --ignore-space-at-eol为空，代码内容未改。
执行未修改的survive_day.eval.evaluate，默认10固定种子、action_repeat=1。
外层Progress对象只记录调用进度并透传标准观测和动作，不更改学生策略或评分。

progress.json：每1000次策略调用更新；agent_calls不是已经完成的正式得分。
policy.json：只有全部十种子成功完成后生成，届时才是完整正式报告。
failure.json：运行出现异常时生成，不能将异常退出当作完整评测。
完整日志：../formal-evaluation.log。

本机首个种子初期约13-15步/秒，十局若全部跑满可能需约5小时，死亡提前结束会缩短时间。
保持电脑供电、避免睡眠、重启或wsl --shutdown。评测是当前运行进程，没有创建定时任务。
本次只读取冻结权重，不训练；旧提交results/policy.json和report.pdf不覆盖。
