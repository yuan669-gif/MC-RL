"""Post-hoc evaluation of all frozen actors on BC test states only."""
from run_open_scan import HERE,read
from open_scan import controller
controller()
from extra_policy20 import Trial,torch,np,tensors
O=HERE/'extra21'
@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cfg=read(O/'config.json')
    ref=[]
    for seed in cfg['eval']:
        p=O/'bc'/str(seed)/'rollout.npz'
        if not p.exists():continue
        with np.load(p) as f:ref.append((f['x'],f['mask'],f['oldlog'],f['actions']))
    x,m,lp,a=[np.concatenate(g) for g in zip(*ref)]
    batch=tensors(x,m)
    rows=['# 同帧策略对照','','固定 BC 组访问的留出图状态，只比较概率，不使用回报更新策略。数值为逐决策平均，包含同图相邻选择。','','|方法|决策数|扫描概率|采木概率|探索概率|与 BC 平均总变差|最大概率动作改变次数|','|---|---:|---:|---:|---:|---:|---:|']
    for k in ['bc','ppo','dapg']:
        path=None if k=='bc' else O/k/str(cfg['train'][-1])/'extra_only.pt'
        model=Trial(k,0,False,path).net
        logits=model(batch)[0]
        prob=logits.softmax(1).numpy()
        if k=='bc':
            base=prob
            assert np.allclose(lp,logits.log_softmax(1).numpy()[np.arange(len(a)),a],atol=2e-5)
        rows.append('|'+k+'|'+str(len(x))+'|'+'|'.join(f'{v:.3%}' for v in prob.mean(0))+f'|{abs(prob-base).sum(1).mean()/2:.3%}|{(prob.argmax(1)!=base.argmax(1)).sum()}|')
    rows+=['','这里的采木指选择采木技能，不保证执行砍伐或拿到木头。两个分布的总变差为对应动作概率之差绝对值求和后除以二。']
    print(chr(10).join(rows[6:9]))
    (O/'PROBE.md').write_text(chr(10).join(rows),encoding='utf8')
if __name__=='__main__':main()


