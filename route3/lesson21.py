"""Report whether the log reward really entered an on-policy sample."""
from pathlib import Path
import numpy as np
import json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def gains(d):
    r=read(d/'result.json')
    stats=read(d/'stats.json')
    with np.load(d/'rollout.npz') as f:
        mask=np.zeros(len(f['tick_rewards']),bool)
        for t,n in zip(f['ticks'],f['spans']):mask[t:t+n]=True
        logs=f['tick_rewards']>1.5
        return [r['times'].get('log1','无'),r['times'].get('log3','无'),stats['logs'],int((mask&logs).sum()),stats['decision_steps'],round(stats['return_sum'],2)]
def main():
    out=['# 课程学习是否让训练拿到了采木反馈','','两轮使用相同 BC 初始文件和训练代码，重新初始化优化器。训练只比较信号覆盖。不同地图的训练回报不能用来证明泛化。','','|轮次|场景|地图|组别|首木刻|三木刻|原木峰值|纳入更新的高奖励刻|采样次数|回报|','|---|---|---|---|---|---|---|---|---|---|']
    for folder in ('extra20','extra21'):
        root=H/folder
        c=read(root/'config.json')
        for i,s in enumerate(c['train']):
            desc='随机' if folder=='extra20' else ['贴近','短距离','偏轴','自然起点'][i]
            for k in ('ppo','dapg'):
                v=gains(root/k/str(s))
                out.append('|'+ '|'.join(map(str,[folder,desc,s,k]+v))+'|')
    out+=['','逐刻检查未折扣奖励超过 1.5 的时刻是否在策略采样覆盖范围内。在此奖励定义下仅靠移动无法触发该阈值。若同刻受伤可能漏记原木奖励。','',
          '训练起点从已有非课程记录选取，仅复用位置与朝向，重新生成世界，不恢复物品或上次攻击进度。偏轴起点在历史朝向上增加 15°。最后一张使用历史自然出生姿态，四张留出图不按有树与否筛选。使用这些地图时不把之前的诊断结果当作独立盲测。']
    (H/'extra21'/'LESSONS.md').write_text('\n'.join(out),encoding='utf8')
    print('\n'.join(out[14:22]))
if __name__=='__main__':main()
