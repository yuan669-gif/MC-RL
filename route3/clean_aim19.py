"""Separate steering labels from overrides using logged proposal types only."""
from steering19 import HERE,json,np,A,MIRROR,rows
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

def labels():
    out={}
    for sub in ('teacher18','teacher18b','event19_live'):
        for f in (HERE/sub).glob('*/trace.jsonl'):
            s=int(f.parent.name)
            if sub=='event19_live' and s<78201:continue
            for r in map(json.loads,f.open()):
                key=(r.get('detail') or {}).get('wood_action')
                if key in ('center_pitch','center_yaw','approach'):
                    out[s,r['tick']]=key
    return out

def main():
    root=HERE/'steering19'
    fold,g,t,x,y=map(np.asarray,zip(*rows()))
    groups=labels()
    expected={'center_yaw':(1,2,3,4),'center_pitch':(5,6),'approach':(0,)}
    agreed=np.array([a in expected[groups[s,i]] for a,s,i in zip(y,g,t)])
    # No teacher tags or label-dependent thresholds at inference.
    v=np.c_[x[:,:2],abs(x[:,0]),abs(x[:,1]),x[:,2:],x[:,1]/np.maximum(x[:,3],1)]
    report=['# 把瞄准和脱困分开','','按日志中的对准方向与最终宏动作类别是否相符，标出疑似被改写的示范。水平对准应对应左右转或左右微调，垂直对准对应上下微调，接近对应前进。无法仅凭日志确定所有改写的原因。训练有原始和过滤两种版本。网络之外的接管逻辑在游戏中仍然必要。','','|分组|总数|不一致|涉及地图|','|---|---:|---:|---:|']
    for i,title in enumerate(['训练','开发','后续四图']):
        bad=(fold==i)&~agreed
        report.append(f'|{title}|{sum(fold==i)}|{bad.sum()}|{len(set(g[bad]))}|')
    report+=['','因前一轮已看过开发图和后续四图，两组均作为诊断。各模型比较相同的类别一致子集，另报不筛选的正确率。筛选只影响训练数据或分组统计，模型只看框的几何与置信度。','','|训练|分组|一致子集正确率|一致子集平均召回|一致子集转向错判前进|一致子集前进错判转向|所有样本正确率|','|---|---|---:|---:|---:|---:|---:|']
    for name,clean,geo in [('原始',False,False),('过滤',True,False),('原始加几何',False,True),('过滤加几何',True,True)]:
        keep=(fold==0)&(agreed if clean else True)
        b=v if geo else x
        X=b[keep]
        m=X.copy()
        m[:,0]*=-1
        a=y[keep]
        model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=3,random_state=0)
        model.fit(np.vstack([X,m]),np.r_[a,MIRROR[a]])
        pred=model.predict(b)
        if clean:
            z=model.tree_
            np.savez(root/('aligned.npz' if geo else 'filtered.npz'),left=z.children_left,right=z.children_right,feature=z.feature,threshold=z.threshold,action=model.classes_[z.value[:,0].argmax(1)],names=A)
            if not geo:
                from aim_student19 import Aim
                student=Aim()
                assert np.array_equal(pred,[student.apply(row) for row in x])
        for i,title in [(1,'开发'),(2,'后续四图')]:
            subset=(fold==i)&agreed
            c=confusion_matrix(y[subset],pred[subset],labels=range(len(A)))
            n=c.sum(1)
            report.append(f'|{name}|{title}|{np.mean(y[subset]==pred[subset]):.2%}|{np.mean(np.diag(c)[n>0]/n[n>0]):.2%}|{c[1:,0].sum()}/{n[1:].sum()}|{c[0,1:].sum()}/{n[0]}|{np.mean(y[fold==i]==pred[fold==i]):.2%}|')
    report+=['','几何特征额外加入水平与垂直偏移绝对值、垂直偏移相对框高的比例。筛选会去掉所有 tree_aim 标签，无法学会独立脱困。不能用筛选后的正确率代表最终执行质量。']
    print(chr(10).join(report))
    (root/'aligned.md').write_text(chr(10).join(report),encoding='utf8')
if __name__=='__main__':main()

