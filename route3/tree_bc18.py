"""Interpretable BC comparison; export raw tree for inference without sklearn."""
from pathlib import Path
import json
import numpy as np
from open_scan import WOOD_ONLY,EXPLORE_END
from student_opening import ACTIONS,FEATURES
HERE=Path(__file__).resolve().parent
OUT=HERE/'context18'
class Inputs:
    def __init__(self):
        self.busy=self.tree=False
    def __call__(self,v):
        late=round(float(v[0])*EXPLORE_END)>=WOOD_ONLY
        if late:
            self.busy|=bool(v[9])
            self.tree|=bool(v[10] or v[11])
        x=v.copy()
        x[17:20]=(late,self.busy,self.tree)
        return x
def checkpoint(path):
    model=json.loads(path.read_text())
    ctx=Inputs()
    def choose(v,m):
        x=ctx(v)
        j=0
        while model['left'][j]>=0:
            j=model['left' if x[model['feature'][j]]<=model['threshold'][j] else 'right'][j]
        return int(np.argmax(np.where(m,model['prob'][j],-np.inf)))
    return choose
def main():
    from sklearn.tree import DecisionTreeClassifier,export_text
    train=[];test=[]
    for folder in [HERE/'teacher18',HERE/'teacher18b']:
        cfg=json.loads((folder/'config.json').read_text())
        for seed in cfg['seeds']:
            assert 78101<=seed<=78112
            path=folder/str(seed)/'teacher.npz'
            if seed in cfg['held_out']:test.append(path);continue
            ctx=Inputs()
            with np.load(path) as d:train.extend((ctx(v),y) for v,y in zip(d['vec'],d['labels']))
    x,y=map(np.array,zip(*train))
    clf=DecisionTreeClassifier(max_depth=5,random_state=0,class_weight='balanced').fit(x,y)
    t=clf.tree_
    print(export_text(clf,feature_names=list(FEATURES[:17]+('joint_window','busy_in_window','tree_in_window')+FEATURES[20:])))
    p=OUT/'tree.json'
    p.write_text(json.dumps(dict(feature=t.feature.tolist(),threshold=t.threshold.tolist(),left=t.children_left.tolist(),right=t.children_right.tolist(),prob=t.value[:,0,:].tolist())))
    for path in test:
        fn=checkpoint(p)
        with np.load(path) as d:
            pred=np.array([fn(v,m) for v,m in zip(d['vec'],d['mask'])])
            print(path.parent.name,'errors',sum(pred!=d['labels']),[(int(d['ticks'][i]),ACTIONS[pred[i]]) for i in np.flatnonzero(np.r_[True,pred[1:]!=pred[:-1]])][:8])
if __name__=='__main__':main()
