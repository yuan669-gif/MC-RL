"""Phase and past evidence only, without teacher actions. Same features in replay and game."""
from fit_opening18 import HERE,torch,np,json,fit_bc,load,actor,ACTIONS,FEATURES
from learn_opening18 import Acting
from open_scan import WOOD_ONLY,EXPLORE_END
from pathlib import Path
import hashlib
ROOT=HERE/'context18'
NAMES=FEATURES[:17]+('joint_window','busy_in_window','tree_in_window')+FEATURES[20:]
class Context:
    def __init__(self,arm):
        assert arm in ('phase','memory')
        self.memory=arm=='memory'
        self.busy=self.tree=False
    def __call__(self,v):
        x=v.copy()
        late=round(float(x[0])*EXPLORE_END)>=WOOD_ONLY
        if self.memory and late:
            self.busy|=bool(v[9])
            self.tree|=bool(v[10] or v[11])
        x[17:20]=(late,self.busy,self.tree)
        return x
def checkpoint(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['features']==NAMES and data['actions']==ACTIONS
    net=actor()
    net.load_state_dict(data['weights'])
    fn=Acting(net)
    state=Context(data['arm'])
    return lambda v,m:fn(state(v),m)
def transform(data,arm):
    x=data['vec'].copy()
    for seed in np.unique(data['groups']):
        ctx=Context(arm)
        for i in np.flatnonzero(data['groups']==seed):x[i]=ctx(x[i])
    return dict(data,vec=x)
def main():
    torch.set_num_threads(1)
    paths=[[],[]]
    for folder in (HERE/'teacher18',HERE/'teacher18b'):
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
        for s in cfg['seeds']:
            assert 78101<=s<=78112
            paths[int(s in cfg['held_out'])].append(folder/str(s)/'teacher.npz')
    train,val=map(load,paths)
    ROOT.mkdir()
    for arm in ('phase','memory'):
        print('BEGIN',arm)
        folder=ROOT/arm
        folder.mkdir()
        model,cm=fit_bc(transform(train,arm),transform(val,arm),30,balanced=True)
        p=folder/'student.pt'
        torch.save(dict(weights=model.state_dict(),features=NAMES,actions=ACTIONS,arm=arm),p)
        report=dict(confusion=cm.tolist(),maps={})
        for path in paths[1]:
            fn=checkpoint(p)
            with np.load(path) as z:
                y,t=z['labels'],z['ticks']
                pred=np.array([fn(v,m) for v,m in zip(z['vec'],z['mask'])])
                ix=np.flatnonzero(np.r_[True,pred[1:]!=pred[:-1]])
                report['maps'][path.parent.name]=dict(errors=int((pred!=y).sum()),switches=[[int(t[i]),ACTIONS[pred[i]]] for i in ix])
        (folder/'offline.json').write_text(json.dumps(report,indent=2))
        print('RESULT',arm,str(report)[:650])
if __name__=='__main__':main()
