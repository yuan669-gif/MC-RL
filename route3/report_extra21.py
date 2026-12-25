"""Read-only paired analysis. No policy updates."""
from pathlib import Path
from statistics import median,mean
import json,hashlib
import numpy as np
H=Path(__file__).resolve().parent
O=H/'extra21'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def report():
    c=read(O/'config.json')
    assert all(hashlib.sha256((H/k).read_bytes()).hexdigest()==v for k,v in c['hashes'].items())
    ledger=list(map(json.loads,(O/'ledger.jsonl').read_text().splitlines()))
    assert len(ledger)==40
    for a,b in zip(ledger[::2],ledger[1::2]):
        assert a['event']=='start' and b['event']=='end'
        assert all(a[k]==b[k] for k in ['arm','seed','train'])
    tlist=c['train'];elist=c['eval']
    assert not set(tlist)&set(elist)
    def stats(s,k):
        d=O/k/str(s)
        z=read(d/'stats.json')
        v=read(d/'result.json')
        assert z['train']==(s in tlist) and z['excluded_from_submission']
        assert (d/'extra_only.pt').exists()==z['train']
        if z['decision_steps']:
            with np.load(d/'rollout.npz') as r:
                assert len(r['actions'])==z['decision_steps'] and r['mask'][np.arange(len(r['actions'])),r['actions']].all()
                assert (r['labels']>=0).all() if k=='dapg' and z['train'] else (r['labels']==-1).all()
                assert r['spans'].sum()==z['credited_ticks']
                assert (r['spans']<=8).all()
        if z['train']:
            assert z['gradient_steps']>0 and abs(z['metrics'][0]['approx_kl'])<1e-5
            assert ('bc_loss' in z['metrics'][0])==(k=='dapg')
        else:assert z['gradient_steps']==0
        assert z['ticks']==v['ticks']
        return dict(z,spawn=v['spawn'],hp=v['final']['life'],times=v['times'])
    train={k:[stats(s,k) for s in tlist] for k in ('ppo','dapg')}
    ev={k:[stats(s,k) for s in elist] for k in ('bc','ppo','dapg')}
    for group in (train,ev):
        for v in zip(*group.values()):assert len(set(tuple(r['spawn']) for r in v))==1
    rows=['# 课外实验，排除于提交与正式成绩之外','','历史 full_run 已记录 175 局。前轮课外 8 局，本轮再加 8 局训练，合计 191 个已结束局，超过 100 局上限至少 91 局。既有其他来源的训练与之有无重叠仍需另列说明。原始日志未裁剪，超额权重只保存在本目录。另有 12 局冻结对照。','','## 训练核对（按课程顺序）','','|方法|地图|采样决策数|逐刻调用数|游戏刻|梯度步|模仿系数|首次模仿损失|参数改变量 L2|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,arr in train.items():
        for s,z in zip(tlist,arr):
            rows.append(f"|{k}|{s}|{z['decision_steps']}|{z['selector_calls']}|{z['ticks']}|{z['gradient_steps']}|{z['bc_coef']:.3f}|{round(z['metrics'][0]['bc_loss'],4) if k=='dapg' else '无'}|{z['weight_change']:.4f}|")
    tot=lambda field:sum(z[field] for a in train.values() for z in a)
    rows+=['',f"本轮共 {tot('decision_steps')} 次采样决策、{tot('selector_calls')} 次选择器调用、{tot('ticks')} 游戏刻、{tot('gradient_steps')} 次优化器更新。旧日志按完成局累计 29,569 个决策。新旧动作粒度不同，单独列示。",'','## 冻结评测','','|模型|首木|三木|四木|32 格|木头峰值中位数|最大半径中位数|自定义回报中位数|自定义回报均值|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,a in ev.items():
        cnt=[sum(r['logs']>=i for r in a) for i in [1,3,4]]+[sum(r['peak']>=32 for r in a)]
        vals=[median(r[q] for r in a) for q in ('logs','peak','return_sum')]+[mean(r['return_sum'] for r in a)]
        rows.append('|'+k+'|'+'|'.join([str(n)+'/4' for n in cnt]+[f'{x:.2f}' for x in vals])+'|')
    rows+=['','|地图|方法|首木刻|三木刻|木头峰值|最大半径，封顶 32|结束生命|自定义回报|','|---|---|---:|---:|---:|---:|---:|---:|']
    for i,s in enumerate(elist):
        for k,a in ev.items():
            r=a[i]
            rows.append(f"|{s}|{k}|{r['times'].get('log1','无')}|{r['times'].get('log3','无')}|{r['logs']}|{r['peak']:.2f}|{r['hp']:.1f}|{r['return_sum']:.2f}|")
    rows+=['','## 解释边界','']
    for k in ['ppo','dapg']:
        d=[a['return_sum']-b['return_sum'] for a,b in zip(ev[k],ev['bc'])]
        rows.append(f"- {k} 相对 BC 的配对回报差依次为 "+'、'.join(f'{x:+.2f}' for x in d)+f"。配对差中位数 {median(d):+.2f}。")
    rows+=['','每局上限 480 刻。标准观测，训练和评测地图分开。每张图各方法复用同一出生姿态和采样随机种子，轮换首先运行的方法。Minecraft 内部模拟仍有波动。所有组共用同一个 event19/bc0.pt，初始化时将策略输出层除以 4 增加采样多样性，新增输入列初始化为零。所有组均按分布采样，包括冻结 BC，因此本表的 BC 基线不同于此前贪心 BC。非扫描动作最多保持 8 刻。','', '奖励按每个新增原木 2 分、首次三木额外 1 分、最远距离每格 1/16 分、首次 32 格额外 1 分，每损失一点生命扣 1 分、每刻扣 0.001 分。表中列全局未折扣和。更新时只用选择器实际控制的区间，外层接管截段，按刻折扣 0.995，GAE 系数 0.99，裁剪 0.2，每局最多 4 步。DAPG 的监督来自训练状态上的开局老师，评测不查询。','', '这段时间内老师偏好扫描和采木。尚未进入 1000 刻后的联合阶段。四图不足以证明稳定优势，实验不能用于推断整日成绩，也不代表路线 3 已在预算内完成。']
    (O/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
    print(chr(10).join(rows[17:26]+rows[41:44]))
if __name__=='__main__':report()


