"""Out-of-map motion prediction. All input windows end before the outcome window."""
from nav_value19 import HERE,features,np,json
from collections import deque
import math
class History:
    def __init__(self):
        self.rows=deque()
    def add(self,t,s):
        while self.rows and self.rows[0][0]<t-72:self.rows.popleft()
        self.rows.append((t,s['x'],s['y'],s['z'],s['yaw']))
    def vec(self):
        t,x,y,z,yaw=self.rows[-1]
        a=math.radians(yaw)
        v=[]
        for k in [8,24,48]:
            _,xx,yy,zz,head=min(self.rows,key=lambda r:abs(t-k-r[0]))
            dx,dz=x-xx,z-zz
            v.extend([math.hypot(dx,dz),-math.sin(a)*dx+math.cos(a)*dz,y-yy,abs((head-yaw+180)%360-180)])
        return np.array(v)
def samples(folder):
    hp=History()
    with np.load(folder/'frames.npz') as z:
        frames=z['frames'];idx={t:i for i,t in enumerate(z['ticks'])}
    a=list(map(json.loads,(folder/'trace.jsonl').open()))
    ticks=np.array([q['tick'] for q in a])
    last=-10
    for i,r in enumerate(a):
        s=r['state'];t=r['tick']
        hp.add(t,s)
        if r['macro']!='explore' or t-last<8 or t<48 or abs(s['pitch']-8)>12 or t not in idx:continue
        j=np.searchsorted(ticks,t+24)
        if j>=len(a) or ticks[j]-t>32 or a[j]['phase']!='explore':continue
        q=a[j]['state'];yaw=math.radians(s['yaw'])
        disp=-(q['x']-s['x'])*math.sin(yaw)+(q['z']-s['z'])*math.cos(yaw)
        yield np.r_[hp.vec(),features(frames[idx[t]])],int(disp>=1 and q['life']>=s['life']),int(folder.name),t
        last=t
if __name__=='__main__':
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score,balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    data=[]
    for folder in ['teacher18','teacher18b','nav_demo19']:
        for path in sorted((HERE/folder).glob('*/trace.jsonl')):
            data.extend(samples(path.parent))
    x,y,g,t=map(np.asarray,zip(*data))
    root=HERE/'progress19'
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/'features.npz',x=x,y=y,g=g,t=t)
    rows=['# 从已有移动记录预测未来进展','','目标为接下来约 24 刻沿视线水平前进至少一格且没有掉血。只统计实际选择探索前进时的画面。每次留出整张地图训练其余地图，按图平均时只算同时含正负例的地图。相邻标签有时间重叠，不能当作独立试验。','','|输入|总样本|地图|有两类的地图|逐图平均 AUC|合并 AUC|平衡准确率|','|---|---:|---:|---:|---:|---:|---:|']
    report={}
    for key,ix in [('图像',slice(12,None)),('位移',slice(None,12)),('联合',slice(None))]:
        pred=np.zeros(len(g));scores={}
        for tr,te in LeaveOneGroupOut().split(x,y,g):
            w=np.array([1/(g==s).sum() for s in g[tr]])
            clf=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=5,max_depth=7,random_state=0,class_weight='balanced')
            clf.fit(x[tr,ix],y[tr],sample_weight=w)
            pred[te]=clf.predict_proba(x[te,ix])[:,1]
            if len(set(y[te]))==2:scores[int(g[te[0]])]=float(roc_auc_score(y[te],pred[te]))
        report[key]=scores
        rows.append(f'|{key}|{len(g)}|{len(set(g))}|{len(scores)}|{np.mean(list(scores.values())):.3f}|{roc_auc_score(y,pred):.3f}|{balanced_accuracy_score(y,pred>=.5):.3f}|')
        print(rows[-1],flush=True)
    rows+=['','这些估计反映既有行为下的前进概率。未选择的方向没有反馈，不能看作转向后的因果收益。']
    (root/'REPORT.md').write_text(chr(10).join(rows),encoding='utf8')
    (root/'scores.json').write_text(json.dumps(report,indent=2))

