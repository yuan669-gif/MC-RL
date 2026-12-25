"""Offline BC ablation. Keep intact maps, downsample only redundant training rows."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEMO=ROOT/'project/mc_hw/runs/full_run/demo'
def make_split(fold,thin=False):
    if fold not in range(4):raise ValueError(fold)
    with np.load(DEMO/'demo_0.npz',allow_pickle=False) as f:
        vec,labels,mask=f['vec'],f['labels'],f['mask']
    assert vec.shape==(10000,61) and mask.shape==(10000,33)
    assert np.all(mask[np.arange(len(labels)),labels])
    # All recorded complete episodes came from a single serial collector.
    records=list(map(json.loads,(DEMO/'demo_0_episodes.jsonl').read_text().splitlines()))
    seed=np.full(len(vec),-1,dtype=np.int64)
    task=np.full(len(vec),'',dtype='<U20')
    val_seeds=[]
    for name in ('shelter','survive_day'):
        maps=sorted(set(r['seed'] for r in records if r['task']==name))
        assert len(maps)==4
        val_seeds.append(maps[fold])
    start=0
    for r in records:
        end=start+r['decisions']
        assert end<=len(vec) and 1000<=r['seed']<=1999
        seed[start:end]=r['seed']
        task[start:end]=r['task']
        start=end
    assert start==9420
    val=np.isin(seed,val_seeds)
    train=(seed>=0)&~val
    if thin:
        # Keep first/last, transitions, and one in eight of an uninterrupted
        # post-seal crouch. Never thin validation data or non-crouch actions.
        idle=(labels==14)&(vec[:,12]>0)&train
        for i in np.flatnonzero(idle):
            if not i or not idle[i-1] or seed[i]!=seed[i-1]:begin=i
            if i+1<len(idle) and idle[i+1] and seed[i+1]==seed[i] and (i-begin)%8:
                train[i]=False
    assert not set(seed[val])&set(seed[train])
    assert set(labels[val])>={14,26,27}
    return dict(train=np.flatnonzero(train),val=np.flatnonzero(val),seed=seed,task=task)

def scores(vec,labels,pred,seed,task):
    """Evaluate full mask predictions on *validation only*. Absent targets have no estimate."""
    assert labels.shape==pred.shape==seed.shape==task.shape
    out={}
    for s in np.unique(seed):
        same=seed==s
        before=same&(vec[:,12]==0)
        def rate(group,hit):
            return {'n':int(group.sum()),'rate':float(hit[group].mean()) if group.any() else None}
        out[int(s)]=dict(task=str(task[same][0]),all=rate(same,pred==labels),
          seal=rate(before&(labels==27),pred==27),dig=rate(before&(labels==26),pred==26),
          false_idle=rate(before&np.isin(labels,[26,27]),pred==14),
          early_seal=rate(before&(labels==26),pred==27),
          stay=rate(same&(vec[:,12]>0)&(labels==14),pred==14))
    return out

def main():
    dest=ROOT/'route3/il_review'
    dest.mkdir(exist_ok=True)
    with np.load(DEMO/'demo_0.npz') as f:y=f['labels'];v=f['vec']
    rows=['# 按地图分组的 BC 验证','','复原旧划分后，两个验证块来自 1704、1894 号，两张图均有其他帧参与训练。新划分每折留出一张庇护图和一张整日图，独立训练各折。没有完整局记录的末尾 580 条不用。','','|验证地图|训练条数|去重复后训练条数|验证条数|下挖标签|封顶标签|','|---|---:|---:|---:|---:|---:|']
    seen=set()
    selectors=[]
    seed_vec=make_split(0)['seed']
    for seed in np.unique(seed_vec):
        indices=np.flatnonzero((seed_vec==seed)&(y==27))
        if len(indices):selectors.append((int(seed),len(indices)))
    assert sum(n for s,n in selectors)==111 and dict(selectors)[1299]==105
    ep=next(r for r in map(json.loads,(DEMO/'demo_0_episodes.jsonl').read_text().splitlines()) if r['seed']==1299)
    assert not ep['success'] and 'sealed' not in ep['milestones']
    for fold in range(4):
        data=make_split(fold)
        thin=make_split(fold,True)
        idx=data['val']
        assert np.array_equal(idx,thin['val'])
        assert set(thin['train'])<=set(data['train'])
        dropped=np.setdiff1d(data['train'],thin['train'])
        assert ((y[dropped]==14)&(v[dropped,12]>0)).all()
        maps=sorted(set(data['seed'][idx].tolist()))
        assert not seen.intersection(maps)
        seen.update(maps)
        rows.append(f"|{maps}|{len(data['train'])}|{len(thin['train'])}|{len(idx)}|{(y[idx]==26).sum()}|{(y[idx]==27).sum()}|")
        sanity=scores(v[idx],y[idx],y[idx],data['seed'][idx],data['task'][idx])
        assert all(x['all']['rate']==1 for x in sanity.values())
        clean=thin['train']
        # A failed episode cannot certify a successful seal. Drop its repeated
        # requests only from the third training arm, never from the validation set.
        clean=clean[~((seed_vec[clean]==1299)&(y[clean]==27))]
        assert np.any(y[clean]==27)
        np.savez_compressed(dest/f'fold{fold}.npz',**data,thin_train=thin['train'],clean_train=clean)
    old=(np.arange(len(y))//256)%20==10
    assert set(data['seed'][old])=={1704,1894} and not np.isin(y[old],[26,27]).any()
    rows+=['','索引对应原始 demo_0.npz。去重复组仅稀疏采样已封顶后的持续潜行，保留首尾和每八条中的一条。全量组与去重复组共用验证样本。以上是标签覆盖量，尚无新训练成绩。','',
    '每个模型从相同随机初始化独立训练，不使用看过这些地图的旧权重。固定轮数，禁止按外层留出图挑轮次。逐图报告封顶与下挖召回、误潜行、提前封顶和封顶后留守。没有对应标签时不计算该项。']
    rows+=['','封顶标签按种子统计为 '+str(selectors)+'。1299 号在 2400 刻内未封顶。第三组 clean_train 在去重复基础上排除该失败局重复封顶标签，保留验证集用于诊断。105 条请求不等于 105 个已验证错误动作。','',
    '当前有效成功案例太少，不能用这些折的总准确率决定上线。务必补采独立的成功封顶、失败后换位、受击后修复轨迹。旧版默认 512 条验证记录有 256 条潜行和 202 条前进，封顶、下挖均为 0。']
    (dest/'分组检查.md').write_text(chr(10).join(rows),encoding='utf8')
    print('\n'.join(rows[6:10]))
if __name__=='__main__':main()
