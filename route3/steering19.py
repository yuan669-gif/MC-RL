"""Fit the observed controller's trunk-centering and step decisions, split by world."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
A=('tree_step','turn_left','turn_right','aim_left','aim_right','aim_up','aim_down','tree_aim')
MIRROR=np.array([0,2,1,4,3,5,6,7])

def vector(b):
    return [b['x']-31.5,b['y']-31.5,b['width'],b['height'],b.get('confidence',0.) or 0.]
def rows():
    for root in ['teacher18','teacher18b','event19_live']:
        cfg=json.loads((HERE/root/'config.json').read_text())
        for s in cfg['seeds']:
            if root=='event19_live' and s<78201:continue
            assert 78101<=s<=78112 or 78201<=s<=78204
            fold=2 if root=='event19_live' else int(s in cfg['held_out'])
            with (HERE/root/str(s)/'trace.jsonl').open() as f:
                for line in f:
                    r=json.loads(line);d=r.get('detail') or {}
                    if d.get('target') is None or d.get('wood_action') not in ('center_pitch','center_yaw','approach'):continue
                    yield fold,s,r['tick'],vector(d['target']),A.index(r['macro'])

def main():
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import confusion_matrix
    root=HERE/'steering19'
    root.mkdir(exist_ok=True)
    folds,g,t,x,y=map(np.array,zip(*rows()))
    tr=folds==0
    assert np.isfinite(x).all() and len(set(g[tr]))<=8
    out=['# 从真实动作学习树干对准和前进','','输入为目标相对画面中心的偏移、宽高和检测置信度。只评估专家记录为对准或接近的片段，标签采用实际执行的宏动作，包含上层改写。未学习何时进入这项技能，也未学习 tree_aim 的连续角度。新图来自开局学生实测，底层仍为原控制器。','','|模型|评估|样本|正确率|出现类别平均召回|转向被错判为前进|前进被错判为转向|','|---|---|---:|---:|---:|---:|---:|']
    details={}
    for name in ('只前进','原始','镜像','镜像加类别平衡'):
        a,b=x[tr],y[tr]
        if name.startswith('镜像'):
            a=np.vstack([a,a*[-1,1,1,1,1]])
            b=np.r_[b,MIRROR[b]]
        model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=3,random_state=0,class_weight=('balanced' if '平衡' in name else None)).fit(a,b)
        pred=model.predict(x) if name!='只前进' else np.zeros_like(y)
        details[name]={}
        for k,title in ((1,'开发'),(2,'新图')):
            i=folds==k
            mat=confusion_matrix(y[i],pred[i],labels=range(len(A)))
            support=mat.sum(1)
            recall=np.diag(mat)[support>0]/support[support>0]
            out.append(f'|{name}|{title}|{sum(i)}|{np.mean(pred[i]==y[i]):.1%}|{recall.mean():.1%}|{mat[1:,0].sum()}/{support[1:].sum()}|{mat[0,1:].sum()}/{support[0]}|')
            print(out[-1])
            details[name][title]=dict(matrix=mat.tolist(),errors=[[int(g[j]),int(t[j]),A[y[j]],A[pred[j]]] for j in np.where(i&(y!=pred))[0]])
        if name!='只前进':
            m=model.tree_
            np.savez(root/(name+'.npz'),left=m.children_left,right=m.children_right,feature=m.feature,threshold=m.threshold,action=model.classes_[m.value[:,0].argmax(1)],names=A)
    out+=['','训练样本 '+str(int(sum(tr)))+' 条。类别顺序为 '+', '.join(A)+'。混淆矩阵行是真实动作，列为预测。相邻帧相关，动作准确率不能换算成采木成功率。']
    (root/'REPORT.md').write_text(chr(10).join(out),encoding='utf8')
    (root/'detail.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()

