"""Compact neural skill selector with causal context. No environment interaction in training."""
from context_bc18 import Context,transform,torch,np,HERE,json,load,fit_bc,Acting,actor,hashlib
from student_opening import ACTIONS,FEATURES,selector
from open_scan import Opening
OUT=HERE/'compact19'
# Stable event features, no raw time, location, camera, previous choice or map.
indices=(7,8,9,10,11,17,18,19)
def project(x):
    out=np.zeros_like(x)
    out[...,list(indices)]=x[...,list(indices)]
    return out

class Student:
    def __init__(self,net):
        self.context=Context('memory')
        self.act=Acting(net)
    def __call__(self,x,m):return self.act(project(self.context(x)),m)

def checkpoint(path):
    c=torch.load(path,map_location='cpu',weights_only=True)
    assert c['indices']==indices and c['actions']==ACTIONS
    model=actor()
    model.load_state_dict(c['state'])
    return Student(model)

def prepared(d):
    data=transform(d,'memory')
    data['vec']=project(data['vec'])
    return data

def cases(net):
    # Stress tests independent of map replay. No gradient updates or labels passed to the actor.
    out={}
    for start in (0,4,11,12):
        for event in ('none','busy','material','box'):
            for offset in (0,52):
                a=Opening()
                b=selector(None,Student(net))
                a.goal=b.goal=4
                state=dict(dist=1.,life=20.,air=300.,pitch=0.,log=0)
                errs=[]
                for t in list(range(14))+[900,999,1000,1001,1052,1053,1350,1599]:
                    active=t==1000+offset
                    box=[20,30,40,110,.8] if (t==start and start<12) or (active and event=='box') else None
                    args=(t,state,box,active and event=='busy',active and event=='material')
                    if a.step(*args)!=b.step(*args):errs.append(t)
                if errs:out[f'{start}_{event}_{offset}']=errs
    return out

def main():
    torch.set_num_threads(1)
    paths=[[],[]]
    for d in (HERE/'teacher18',HERE/'teacher18b'):
        cfg=json.loads((d/'config.json').read_text())
        assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
        for s in cfg['seeds']:
            assert 78101<=s<=78112
            paths[int(s in cfg['held_out'])].append(d/str(s)/'teacher.npz')
    train,val=[prepared(load(files)) for files in paths]
    OUT.mkdir()
    results={}
    for seed in (0,1,2):
        model,cm=fit_bc(train,val,30,seed=seed,balanced=True)
        path=OUT/f'bc{seed}.pt'
        torch.save(dict(indices=indices,actions=ACTIONS,state=model.state_dict(),seed=seed),path)
        bad=cases(checkpoint(path).act.net)
        results[seed]=dict(confusion=cm.tolist(),case_failures=bad)
        print('SUMMARY',seed,cm.tolist(),len(bad),list(bad)[:3],flush=True)
    (OUT/'checks.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
