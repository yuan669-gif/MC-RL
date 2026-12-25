"""Matched gameplay comparisons with separate exploration and wood counts."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf8'))
rows=['# 同出生点探索对照','','三组改动都用同一份开局 BC。78101 的起始参照为原专家，其余两张为开局学生。比较三组改动时使用相同的学生，保留课程默认观测。各局上限 1600 刻。78101 属于开局训练图，78112 属于开局开发图，78201 是开局拟合之外的图。三张图均不参与通行预测模型拟合。','','|图号|版本|最大半径|32 格刻|第 3 木刻|结束生命|模型判断次数|','|---|---|---:|---:|---:|---:|---:|']
for seed in (78201,78101,78112):
    ref='teacher18' if seed==78101 else 'event19_live'
    for name,label in [(ref,'起始参照'),('movement19','跨短暂中断保留位移'),('contour_live19','沿同侧绕行'),('guided19','模型辅助')]:
        d=HERE/name/str(seed)
        r=read(d/'result.json')
        if name==ref:start=r['spawn']
        else:
            assert start==r['spawn'] and read(d/'decisions.json')['same_spawn']
            assert read(d.parent/'config.json')['sha']==read(HERE/'event19_live'/'config.json')['sha']
        rows.append(f"|{seed}|{label}|{r['radius1600']:.2f}|{r['marks']['explore'].get('dist32','无')}|{r['times'].get('log3','无')}|{r['final']['life']}|{len(r.get('progress_policy',[]))}|")
        if name=='guided19':print(seed,r.get('progress_policy'))
rows+=['','## 模型适用范围','','只在连续受阻或长期没有向外进展时评估当前方向。低概率则选择未反复撞过的侧向，高概率可暂缓一次回正。只在 78301 至 78308 八张非课程地图的 615 个窗口上训练。原先十一张有窗口的非课程地图共 260 个样本，合并 AUC 约 0.894，平衡准确率 79.4%。直接按过去 24 刻前进一格判断，AUC 约 0.869，平衡准确率 80.3%。','','训练样本集中在实际前进的帧，触发转向时的状态分布可能不同。模型没有看见备选方向的未来，绕行方向仍由规则选择。']
(HERE/'guided19'/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
print(chr(10).join(rows[6:18]))


