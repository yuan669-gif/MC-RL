"""Exact probability of following the reference path. No environment, no updates."""
from event19 import HERE,torch,checkpoint,prepared,json,load,np
from learn_opening18 import tensors

@torch.no_grad()
def diagnose():
    torch.set_num_threads(1)
    paths=[]
    for d in (HERE/'teacher18',HERE/'teacher18b'):
        cfg=json.loads((d/'config.json').read_text())
        paths.extend(d/str(s)/'teacher.npz' for s in cfg['held_out'])
    data=prepared(load(paths))
    g,y=data['groups'],data['labels']
    mask=data['mask']
    rows=['# 从 BC 切换到随机采样时会发生什么','','固定四张开发地图的专家输入和合法动作，按每一步条件概率相乘，计算沿同一观测序列始终选择专家动作的概率。允许采样偏离之后的行为未知。假定外界变化固定。温度仅在离线诊断中更改。','','|种子|温度|贪心分歧数|各步非专家概率之和|平均熵（nat）|各图至少偏离一次的概率，按下方图号排序|','|---:|---:|---:|---:|---:|---|']
    for seed in (0,1,2):
        net=checkpoint(HERE/'event19'/f'bc{seed}.pt').act.net
        logits=net(tensors(data['vec'],mask))[0].double()
        for temp in (1.,1.5,2.,3.):
            logp=(logits/temp).masked_fill(~torch.as_tensor(mask),-torch.inf).log_softmax(1)
            p=logp.exp()
            ent=-(p*logp.masked_fill(~torch.as_tensor(mask),0.)).sum(1).mean().item()
            ll=logp.numpy()[np.arange(len(y)),y]
            d=-np.expm1(ll).sum()
            err=(logp.argmax(1).numpy()!=y).sum()
            probs=', '.join(f'{-np.expm1(ll[g==s].sum()):.3%}' for s in np.unique(g))
            rows.append(f'|{seed}|{temp}|{err}|{d:.5f}|{ent:.7f}|{probs}|')
            if not seed:print(rows[-1])
    rows+=['','图号顺序为 '+', '.join(map(str,np.unique(g)))+'。','各步概率之和只描述固定输入上的概率质量。一次偏离就可能改变后续输入，不能当成实际游戏分歧数或得分。','若后续有在线预算，提高采样温度必须让采样和 PPO 更新同时使用同一个温度，并保存采样时的对数概率。本次没有采集在线训练轨迹或更新权重。']
    (HERE/'event19'/'sampling.md').write_text(chr(10).join(rows),encoding='utf8')
if __name__=='__main__':diagnose()

