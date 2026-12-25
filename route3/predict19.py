"""Small progress classifier, portable inference without sklearn in the Minecraft environment."""
from progress19 import History,features,np,HERE,math
PATH=HERE/'progress19'/'forest.npz'
class Forest:
    def __init__(self):
        with np.load(PATH,allow_pickle=False) as z:
            self.trees=z['trees']
            assert set(z['groups'])==set(range(78301,78309))
    def predict(self,x):
        t=self.trees
        ix=np.arange(len(t))
        j=np.zeros(len(t),int)
        for _ in range(8):
            f,thr,l,r,p=t[ix,j].T
            j=np.where(l<0,j,np.where(x[f.astype(int)]<=thr,l,r)).astype(int)
        return float(p.mean())

def train():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    with np.load(HERE/'progress19'/'features.npz') as z:
        x,y,g=z['x'],z['y'],z['g']
    tr=(g>=78301)&(g<=78308)
    assert not np.any(np.isin(g[tr],[78101,78112,78201]))
    w=np.array([1/(g==s).sum() for s in g[tr]])
    clf=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=5,max_depth=7,random_state=0,class_weight='balanced')
    clf.fit(x[tr],y[tr],sample_weight=w)
    trees=np.zeros((96,255,5))
    for i,e in enumerate(clf.estimators_):
        m=e.tree_
        trees[i,:m.node_count]=np.c_[m.feature,m.threshold,m.children_left,m.children_right,m.value[:,0,1]/m.value[:,0].sum(axis=1)]
    np.savez_compressed(PATH,trees=trees,groups=np.unique(g[tr]))
    f=Forest()
    p=np.array([f.predict(a.astype('f')) for a in x])
    assert np.allclose(p,clf.predict_proba(x)[:,1])
    for name,prob in [('combined',p),('history_8',x[:,1]),('history_24',x[:,5])]:
        print(name,'train',tr.sum(),'out',(~tr).sum(),roc_auc_score(y[~tr],prob[~tr]),balanced_accuracy_score(y[~tr],prob[~tr]>=(1 if name=='history_24' else .5)))
if __name__=='__main__':train()

