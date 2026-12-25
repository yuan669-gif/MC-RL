"""BC ablation, fixed map split. Preserve original plain and balanced weights."""
from fit_opening18 import HERE, ACTIONS, FEATURES, torch, np, json, load, fit_bc, checkpoint
from learn_opening18 import tensors
import hashlib

def train():
    torch.set_num_threads(1)
    paths=[[],[]]
    for folder in [HERE/'teacher18',HERE/'teacher18b']:
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
        for seed in cfg['seeds']:
            assert 78101<=seed<=78112
            paths[int(seed in cfg['held_out'])].append(folder/str(seed)/'teacher.npz')
    tr,va=map(load,paths)
    assert len(tr['vec'])==8635 and len(va['vec'])==5428
    assert FEATURES[17:20]==('prev_scan','prev_wood','prev_explore')
    # Silence only the three previous-choice dimensions. Use exactly the old
    # class-balanced training stream for the first arm.
    tr['vec'][:,17:20]=0
    va['vec'][:,17:20]=0
    edge=np.flatnonzero((tr['labels'][1:]!=tr['labels'][:-1])&
                        (tr['groups'][1:]==tr['groups'][:-1]))+1
    neighbors=np.unique(np.r_[edge,edge-1])
    root=HERE/'switch_bc18'
    root.mkdir()
    for arm in ['no_previous','no_previous_edges']:
        print('BEGIN',arm,'real transitions',len(edge),flush=True)
        data=tr
        if arm.endswith('edges'):
            # Replicate both sides equally, keeping total optimizer steps equal
            # via a fixed-size resample within each class.
            rng=np.random.RandomState(0)
            ix=np.arange(len(tr['labels']))
            for label in range(3):
                pool=neighbors[tr['labels'][neighbors]==label]
                if not len(pool):continue
                replace=np.setdiff1d(np.where(tr['labels']==label)[0],neighbors)
                k=min(len(replace)//4,15*len(pool))
                ix[rng.choice(replace,k,replace=False)]=rng.choice(pool,k,replace=True)
            data={k:v[ix] for k,v in tr.items()}
        net,cm=fit_bc(data,va,30,balanced=True)
        with torch.no_grad():
            net.vec[0].weight[:,17:20].zero_()
        folder=root/arm
        folder.mkdir()
        p=folder/'student.pt'
        torch.save(dict(weights=net.state_dict(),actions=ACTIONS,features=FEATURES,epochs=30,seed=0),p)
        policy=checkpoint(p)
        report=dict(confusion=cm.tolist(),by_map={},online_steps=0,train_transitions=int(len(edge)))
        for path in paths[1]:
            with np.load(path) as z:
                v,m,t,y=(z[k] for k in ('vec','mask','ticks','labels'))
            pred=[]
            for row,mask in zip(v,m):
                x=row.copy()
                if pred:
                    x[17:20]=0
                    x[17+pred[-1]]=1
                pred.append(policy(x,mask))
            pred=np.array(pred)
            switches=np.flatnonzero(np.r_[True,pred[1:]!=pred[:-1]])
            report['by_map'][path.parent.name]=dict(errors=int((pred!=y).sum()),
                first_explore=int(t[pred==2][0]) if np.any(pred==2) else None,
                switches=[[int(t[i]),ACTIONS[pred[i]]] for i in switches])
        (folder/'offline.json').write_text(json.dumps(report,indent=2))
        print('REPLAY',str(report)[:950],flush=True)
if __name__=='__main__':train()
